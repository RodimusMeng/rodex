"""Program improvement with bounded candidates and whole-system validation.

The runtime and validators are the same ones used on subsequent tasks. Public
agent tools can propose and evaluate; promotion and final test are host-owned.
No test results enter the modification session.
"""
from pathlib import Path
import json
import math
import time

from agent_retarget.rgbd.visual_evidence import digest, write
from .experience import load, materialize, fingerprint
from .observe import obj
from .program import Tool, ToolFeedbackError
from .session import run
from .batch import run_batch, validate_resources


def validate_plan(plan):
    required = {'name','base_release','development','validation','test','metrics',
                'max_candidates','max_rounds','program_wall_s'}
    optional = {'mode', 'development_rounds', 'resources', 'source_manifest',
                'source_manifest_sha256', 'require_library_consumption'}
    if not required <= set(plan) or set(plan)-required-optional or not isinstance(plan['name'], str) or not plan['name'].strip():
        raise ValueError('RSI needs an explicit named, fixed-split experiment plan')
    mode = plan.get('mode', 'legacy')
    if mode not in ('legacy', 'solver_improvement', 'reference_improvement', 'pipeline_improvement'):
        raise ValueError('Unknown RSI mode')
    if mode in ('solver_improvement', 'reference_improvement', 'pipeline_improvement'):
        if type(plan.get('development_rounds')) is not int or plan['development_rounds'] != 5:
            raise ValueError('Solver improvement requires five development rounds AFTER baseline')
        if type(plan['max_candidates']) is not int or plan['max_candidates'] < 5:
            raise ValueError('Candidate ceiling must accommodate five development revisions')
    elif 'development_rounds' in plan:
        raise ValueError('development_rounds is specific to solver_improvement')
    if type(plan.get('require_library_consumption', False)) is not bool:
        raise ValueError('Library consumption policy is a fixed host boolean')
    if plan.get('require_library_consumption') and mode == 'legacy':
        raise ValueError('Explicit numerical library-use admission requires the five-round RSI mode')
    source_manifest_inputs(plan)
    if 'resources' in plan:
        validate_resources(plan['resources'])
        if mode == 'reference_improvement':
            raise ValueError('GPU task resources apply to dynamics batches, not reference-only development')
    seen = set(); inputs = {}; task_bindings = set()
    for split in ('development', 'validation', 'test'):
        tasks = plan[split]
        if not isinstance(tasks, list) or not tasks:
            raise ValueError('Development, validation and unseen test each need actual tasks')
        split_sources = set()
        for task in tasks:
            if set(task) != {'name','source_id','task_plan'} or any(not isinstance(v,str) or not v for v in task.values()):
                raise ValueError('Named sources and actual task plans are required')
            if task['source_id'] in seen:
                raise ValueError('A source cannot leak across RSI splits')
            split_sources.add(task['source_id'])
            task_plan = json.loads(Path(task['task_plan']).read_text())
            reference = json.loads(Path(task_plan['reference_plan']).read_text())
            manifest = digest(reference['manifest'])
            if manifest in inputs and inputs[manifest] != (split, task['source_id']):
                raise ValueError('Same input appears under another source/split name')
            inputs[manifest]=(split,task['source_id'])
            signature=digest(task['task_plan'])
            if signature in task_bindings:
                raise ValueError('Exact task configuration is duplicated')
            task_bindings.add(signature)
        if split == 'validation' and len(split_sources) < 2:
            raise ValueError('RSI promotion requires multiple validation sources')
        seen.update(split_sources)
    if type(plan['max_candidates']) is not int or plan['max_candidates'] < 1:
        raise ValueError('Positive finite candidate budget required')
    if type(plan['max_rounds']) is not int or plan['max_rounds'] < 1 or plan['program_wall_s'] <= 0:
        raise ValueError('Positive host session/program budgets required')
    if not plan['metrics']:
        raise ValueError('Predeclare a comparison criterion')
    for rule in plan['metrics']:
        if set(rule) != {'path','direction','tolerance'} or rule['direction'] not in ('min','max'):
            raise ValueError('Unknown comparison rule')
        if not isinstance(rule['path'], str) or not math.isfinite(rule['tolerance']) or rule['tolerance'] < 0:
            raise ValueError('Invalid comparison metric or tolerance')
    if mode == 'reference_improvement':
        from .reference_development import validate_reference_tasks
        validate_reference_tasks(plan)
        required_metrics={'metrics.object_position_m','metrics.object_rotation_rad'}
        if not required_metrics <= {r['path'] for r in plan['metrics']}:
            raise ValueError('Reference RSI must preserve both original-object position and rotation losses')
    load(plan['base_release'])


def source_manifest_inputs(plan):
    """Bind every declared source/split without exposing host locators to RSI."""
    keys = {'source_manifest', 'source_manifest_sha256'}
    if not keys & set(plan):
        return {}
    if not keys <= set(plan):
        raise ValueError('The host source manifest and its exact identity are required together')
    path = Path(plan['source_manifest']).resolve()
    if digest(path) != plan['source_manifest_sha256']:
        raise ValueError('Frozen source manifest changed')
    value = json.loads(path.read_text())
    if value.get('schema') != 'oakink1-frozen-source-split-v1':
        raise ValueError('Unknown host source split manifest')
    records = value['candidates']
    if value['candidate_count'] != len(records) or len({r['name'] for r in records}) != len(records):
        raise ValueError('Source manifest has duplicated or missing named cases')
    fixed = {str(path): digest(path)}
    for child, signature in value['input_sha256'].items():
        if digest(child) != signature:
            raise ValueError('Original source index changed after split freezing')
        fixed[child] = signature
    groups = {}
    reference_variants = plan.get('mode') == 'reference_improvement'
    for split in ('development', 'validation', 'test'):
        declared = [r for r in records if r['split'] == split]
        expected = [(r['name'], r['source_id']) for r in declared]
        actual = [(t['name'], t['source_id']) for t in plan[split]]
        matches = (list(dict.fromkeys(t['source_id'] for t in plan[split])) == [r['source_id'] for r in declared]
                   if reference_variants else actual == expected)
        if not matches or len({t['name'] for t in plan[split]}) != len(plan[split]):
            raise ValueError('RSI must retain every frozen source in its original split/order')
        by_source = {r['source_id']:r for r in declared}
        for task in plan[split]:
            original = by_source[task['source_id']]
            task_path = Path(task['task_plan']).resolve()
            task_value = json.loads(task_path.read_text())
            reference_path = Path(task_value['reference_plan']).resolve()
            reference = json.loads(reference_path.read_text())
            spec = (task_value['reference_development']['source_spec'] if reference_variants
                    else reference.get('provided_source',{}))
            if 'annotated_preparation' not in spec:
                raise ValueError('Frozen OakInk source identity needs its existing annotated provider')
            descriptor_path = Path(spec['annotated_preparation']).resolve()
            descriptor = json.loads(descriptor_path.read_text())
            if descriptor.get('source_id') != original['source_id']:
                raise ValueError('Task label points to a different actual annotated source')
            package_path = Path(descriptor['original_inputs']['source_package.json']).resolve()
            if package_path != Path(original['source_package']).resolve():
                raise ValueError('Task descriptor points to a different original source package')
            package = json.loads(package_path.read_text())
            if (package.get('source_id') != original['source_id']
                    or set(package['meshes']) != {original['object_id']}):
                raise ValueError('Actual source package identity or object differs from its frozen group')
            for child, bound in ((descriptor_path,reference['input_sha256']),
                                 (package_path,descriptor['input_sha256'])):
                signatures = {str(Path(p).resolve()):signature for p,signature in bound.items()}
                if signatures.get(str(child)) != digest(child):
                    raise ValueError('Actual source/provider identity is not bound by its parent plan')
            fixed.update({str(p):digest(p) for p in (task_path,reference_path,descriptor_path,package_path)})
        groups[split] = {k: {r[k] for r in declared} for k in ('source_id','object_id','subject_id')}
    if sum(len({t['source_id'] for t in plan[s]}) for s in groups) != len(records):
        raise ValueError('Unrecognized split or source omitted from the task denominator')
    for a, b in (('development','validation'),('development','test'),('validation','test')):
        if any(groups[a][k] & groups[b][k] for k in groups[a]):
            raise ValueError('Source, object or participant leaked across frozen splits')
    return fixed


def library_use(rows, experience, parent, output):
    """Host evidence of actual revised-program use, separate from its scores.

    Reuse existing program call ledgers and numerical receipts. This is not a
    new executor, a causal improvement claim, or permission to inspect tests.
    """
    import hashlib
    import numpy as np
    current = load(experience, allow_candidate=True)
    prior = load(parent, allow_candidate=True)
    old = {(e['role'],e['name']):fingerprint(e) for e in prior['entries']}
    changed = [e for e in current['entries'] if old.get((e['role'],e['name'])) != fingerprint(e)]
    uses = []
    errors = []
    evidence = {str(Path(experience).resolve()):digest(experience),str(Path(parent).resolve()):digest(parent)}

    def read(path):
        path = Path(path)
        value = json.loads(path.read_text())
        evidence[str(path.resolve())] = digest(path)
        return value

    def contains(value, target):
        if value == target:
            return True
        if isinstance(value, dict):
            return any(contains(v,target) for v in value.values())
        if isinstance(value, list):
            return any(contains(v,target) for v in value)
        return False

    def arrays_differ(before, after, key):
        for path in (before, after):
            evidence[str(Path(path).resolve())] = digest(path)
        with np.load(before,allow_pickle=False) as a, np.load(after,allow_pickle=False) as b:
            return a[key].shape == b[key].shape and not np.array_equal(a[key],b[key])

    for entry in changed:
        entry_hash = fingerprint(entry)
        for original in rows:
            row = selected_row(original)
            if row.get('algorithm_returncode', row['returncode']) or not row['score']['complete']:
                continue
            root = Path(row['task_output']).resolve()
            for call in root.rglob('EXPERIENCE_CALL.json'):
                try:
                    invoked = read(call)
                    if (invoked.get('entry_sha256') != entry_hash or invoked.get('name') != entry['name']
                            or invoked.get('role') != entry['role']):
                        continue
                    folder = call.parent
                    executed = read(folder/'RESULT.json')
                    code = folder/'program.py'
                    if (not executed.get('ok') or digest(code) != executed['program_sha256']
                            or digest(code) != hashlib.sha256(entry['program'].encode()).hexdigest()):
                        continue
                    evidence[str(code)] = digest(code)
                    stage = next((p for p in folder.parents if p.is_relative_to(root)
                                  and (p/'EXPERIENCE_INPUT.json').is_file()), None)
                    if stage is not None:
                        bound = read(stage/'EXPERIENCE_INPUT.json')
                        if (bound.get('role') != entry['role'] or bound['bundle_sha256'] != digest(experience)
                                or bound['content_sha256'] != current['content_sha256']
                                or not any(fingerprint(e)==entry_hash for e in bound['entries'])):
                            raise ValueError('Program call is not bound to this exact candidate library')
                    elif row.get('task_kind') == 'reference_improvement':
                        bound = read(root/'PRIVATE_INPUTS.json')
                        if bound['input_sha256'].get(str(Path(experience).resolve())) != digest(experience):
                            raise ValueError('Reference call lacks the exact host library binding')
                        stage = root
                    else:
                        continue
                    trace = executed.get('tool_calls', [])
                    numerical = []
                    if row.get('task_kind') == 'reference_improvement':
                        actual = [c for c in trace if c['name']=='translate_object' and c['feedback'].get('ok')]
                        if actual and arrays_differ(root/'inputs/PERTURBED_REFERENCE.npz',root/'execution/REFERENCE.npz','object_transforms'):
                            numerical.append(dict(kind='complete_reference_array',consumer=str(root/'execution/REFERENCE.npz')))
                    else:
                        proposals = {c['feedback']['value']['reference_conditioning_sha256'] for c in trace
                            if c['name']=='configure_retarget' and c['feedback'].get('ok')}
                        solved = [c['feedback']['value'] for c in trace if c['name']=='optimize_solution' and c['feedback'].get('ok')]
                        for report_path in stage.rglob('execution/EXECUTION.json'):
                            report = read(report_path)
                            if (not report.get('full_source_coverage') or not report.get('independently_replayed')
                                    or report.get('failure') or digest(report_path.parent/'execution.npz')!=report['execution_sha256']):
                                continue
                            evidence[str(report_path.parent/'execution.npz')] = report['execution_sha256']
                            delivery_path = stage/'RETARGET_DELIVERY.json'
                            tool_result_path = report_path.parent.parent/'TOOL_RESULT.json'
                            if solved and delivery_path.is_file() and tool_result_path.is_file():
                                delivery, tool_result = read(delivery_path), read(tool_result_path)
                                identity = report['execution_sha256']
                                if (delivery.get('execution_sha256') == identity
                                        and tool_result.get('execution_sha256') == identity
                                        and delivery.get('full_optimization_attempt_consumed') is True
                                        and delivery.get('full_execution') and delivery.get('independent_replay')
                                        and any(s and all(tool_result.get(k)==v for k,v in s.items()) for s in solved)):
                                    numerical.append(dict(kind='complete_stock_solve_called',consumer=str(report_path),
                                        execution_sha256=identity,tool_result=str(tool_result_path),delivery=str(delivery_path)))
                            consumer_path = report_path.parent/'RETARGET_CONDITIONING.json'
                            if not consumer_path.is_file():
                                continue
                            consumer = read(consumer_path)
                            receipt_path = Path(consumer['receipt'])
                            signature = digest(receipt_path)
                            if (consumer['sha256'] != signature or report.get('retarget_conditioning',{}).get('receipt_sha256') != signature):
                                continue
                            packet = read(receipt_path)
                            recipe = read(packet['recipe_path'])
                            returned_recipe = bool(recipe) and contains(executed.get('value'),recipe)
                            if signature not in proposals and not returned_recipe:
                                continue
                            problem_path = report_path.parent.parent/'solver/PROBLEM.json'
                            if not problem_path.is_file():
                                continue
                            problem = read(problem_path)
                            if (problem.get('robot_reference_conditioning',{}).get('sha256') != signature
                                    or problem['reference_sha256'] != digest(packet['reference_path'])
                                    or problem['objective_sha256'] != digest(problem_path.parent/'objective.npz')):
                                raise ValueError('Conditioning was not consumed by the matching solver objective')
                            evidence[str(problem_path.parent/'objective.npz')] = problem['objective_sha256']
                            for field in ('input_sha256','output_sha256','primitive_sha256'):
                                for path, signature in packet[field].items():
                                    if digest(path)!=signature:raise ValueError('Numerical conditioning evidence changed')
                                    evidence[path]=signature
                            static = arrays_differ(Path(packet['parent'])/'reference.npz',packet['reference_path'],'qpos')
                            live = any(event.get('warmstart_mix',0)>0 and event.get('proposal_reachable') is True
                                and any(abs(v)>0 for key in ('translation_correction_m','rotation_correction_rad') for v in event[key])
                                for window in report.get('windows',[]) for event in window.get('live_object_relative_grasp_proposals',[]))
                            if static or live:
                                numerical.append(dict(kind='robot_conditioning_consumed',consumer=str(consumer_path),
                                    receipt=str(receipt_path),static_robot_change=static,live_warmstart_change=live))
                    if numerical:
                        uses.append(dict(name=entry['name'],role=entry['role'],entry_sha256=entry_hash,
                            source_id=row['source_id'],call=str(call),consumers=numerical))
                except (ValueError,KeyError,OSError,TypeError) as error:
                    errors.append(dict(call=str(call),error_type=type(error).__name__,error=str(error)))
    used = {u['entry_sha256'] for u in uses}
    intervened = {u['entry_sha256'] for u in uses if any(c['kind'] in
        ('robot_conditioning_consumed','complete_reference_array') for c in u['consumers'])}
    result = dict(schema='dex-rsi-library-use-v1',required_entries=[dict(name=e['name'],role=e['role'],entry_sha256=fingerprint(e)) for e in changed],
        uses=uses,unconsumed_entries=[e['name'] for e in changed if fingerprint(e) not in used],
        accepted=bool(changed) and not errors and all(fingerprint(e) in used for e in changed),
        intervention_accepted=bool(changed) and not errors and all(fingerprint(e) in intervened for e in changed),
        entries_without_intervention=[e['name'] for e in changed if fingerprint(e) not in intervened],
        errors=errors,input_sha256=evidence,
        guarantees='Exact program and numerical consumption only; quality, generalization and release require independent full-task comparisons')
    write(output,result)
    return result


def selected_row(row):
    """Host-selected repaired main path; the original first attempt stays intact."""
    # A repaired display/graph fault is distinct from both the raw process
    # exit and manipulation success. Trust only the host's sealed evidence.
    from .postprocessing_repair import recover_postprocessing,recover_cost_reconstruction
    row = dict(row)
    row.pop('algorithm_returncode', None)
    row.pop('postprocessing_repair', None)
    if row.get('task_output') and row.get('task_result'):
        cost_row,cost_inputs=recover_cost_reconstruction(row)
        # The graph receipt certifies the unchanged original row. A separately
        # sealed cost supplement does not rewrite that graph or its input hash.
        if cost_inputs:
            row['cost']=cost_row['cost_reconstruction']['original_cost']
            row.pop('cost_reconstruction',None)
        row, _ = recover_postprocessing(row)
        if cost_inputs:
            row['cost']=cost_row['cost']
            row['cost_reconstruction']=cost_row['cost_reconstruction']
    selected = row.get('selected_result')
    if selected is None:
        return row
    if selected.get('kind') != 'offline_repair' or row.get('repaired_main_path_complete') is not True:
        raise ValueError('RSI selected result needs a completed host-designated offline repair')
    result = dict(row)
    for key in ('score', 'metrics', 'peer_metrics'):
        result[key] = selected[key]
    # Process errors cannot be hidden by an otherwise valid candidate artifact.
    result['returncode'] = row['returncode'] or selected.get('returncode', 0)
    if 'algorithm_returncode' in row:
        result['algorithm_returncode'] = row['algorithm_returncode'] or selected.get('returncode', 0)
    return result


def _number(row, path):
    value = row
    for key in path.split('.'):
        value = value[key]
    if type(value) not in (int,float,bool) or not math.isfinite(value):
        raise ValueError('Metric is absent or nonnumeric: '+path)
    return float(value)


def compare(baseline, candidate, rules):
    if [(r.get('name'),r['source_id']) for r in baseline] != [(r.get('name'),r['source_id']) for r in candidate] or not baseline:
        raise ValueError('Paired comparison must preserve the exact full denominator/order')
    rows=[]; improved=False; all_valid=True
    for before, after in zip(baseline,candidate):
        before, after = selected_row(before), selected_row(after)
        differences=[]; okay=True
        # Infrastructure errors / incomplete task attempts cannot earn promotion.
        for side in (before, after):
            if side.get('algorithm_returncode', side['returncode']) or not side['score']['complete'] or side['score'].get('artifacts_complete') is False:
                okay=False
        if (after.get('metrics') or {}).get('physical_valid') is False:
            okay=False
        for rule in rules:
            try:
                a,b = _number(before,rule['path']),_number(after,rule['path'])
                gain=(b-a) if rule['direction']=='max' else (a-b)
                passed=gain >= -rule['tolerance']
                improved |= gain > rule['tolerance']
                differences.append(dict(rule=rule,before=a,after=b,gain=gain,non_regression=passed))
                okay &= passed
            except (KeyError,TypeError,ValueError):
                okay=False; differences.append(dict(rule=rule,missing=True,non_regression=False))
        rows.append(dict(source_id=before['source_id'],non_regression=bool(okay),metrics=differences))
        all_valid &= okay
    return dict(accepted=bool(all_valid and improved), non_regression=bool(all_valid),
                strict_improvement=bool(improved), source_denominator=len({r['source_id'] for r in rows}),
                task_denominator=len(rows), paired=rows)


def public_feedback(rows):
    """Explicit development projection; host paths and evaluator files stay private."""
    def peer(row):
        value=row.get('peer_metrics') or {}
        primary=value.get('primary_variant')
        return dict(primary_variant=primary,
            tracking_metrics=(value.get('variants') or {}).get(primary),
            reference_kind=value.get('reference_kind'),task_success=None)
    def recovery(row):
        value=row.get('recovery',{});metrics=value.get('metrics') or {}
        return dict(score=value.get('score'),estimated_reference_agreement=metrics.get('estimated_reference_agreement'),
            provided_reference_agreement=metrics.get('provided_reference_agreement'),reference_kind=metrics.get('reference_kind'),
            physical_valid=metrics.get('physical_valid'),source_video_review=metrics.get('source_video_review'),
            peer_tracking_metrics=peer(value))
    projected = [selected_row(row) for row in rows]
    result = [dict(name=row['name'], source_id=row['source_id'], status=row['status'],
        score=row['score'], wall_s=row['wall_s'],cost=row.get('cost'),
        original_returncode=row['returncode'],
        algorithm_returncode=row.get('algorithm_returncode', row['returncode']),
        postprocessing_fault_repaired='postprocessing_repair' in row,
        recovery=recovery(row),
        recoveries=[dict(cycle=r['cycle'],**recovery({'recovery':r})) for r in row.get('recoveries',[])],
        reference_revisions=[dict(revision=r['revision'],score=r['score'],
            estimated_reference_agreement=(r['metrics'] or {}).get('estimated_reference_agreement'),
            provided_reference_agreement=(r['metrics'] or {}).get('provided_reference_agreement'),
            reference_kind=(r['metrics'] or {}).get('reference_kind'),
            physical_valid=(r['metrics'] or {}).get('physical_valid'),
            source_video_review=(r['metrics'] or {}).get('source_video_review'),peer_tracking_metrics=peer(r)) for r in row.get('reference_revisions',[])],
        estimated_reference_agreement=(row['metrics'] or {}).get('estimated_reference_agreement'),
        provided_reference_agreement=(row['metrics'] or {}).get('provided_reference_agreement'),
        reference_kind=(row['metrics'] or {}).get('reference_kind'),
        physical_valid=(row['metrics'] or {}).get('physical_valid'),
        source_video_review=(row['metrics'] or {}).get('source_video_review'),peer_tracking_metrics=peer(row)) for row in projected]
    for original, item in zip(rows, result):
        item['reconciled_delivery']=dict(historical_returncode=item['original_returncode'],
            current_algorithm_returncode=item['algorithm_returncode'],
            graph_postprocessing_repaired=item['postprocessing_fault_repaired'],
            physical_execution_complete=item['score'].get('complete'),
            artifacts_complete=item['score'].get('artifacts_complete'),
            source_consistent=item['score'].get('source_consistent'),
            interpretation='Historical host/program exit and current sealed delivery are separate; task fidelity is unchanged')
        if original.get('task_kind') == 'reference_improvement':
            measured=original.get('metrics') or {}
            item['task_kind']='reference_improvement'
            item['reference_reconstruction']={k:measured.get(k) for k in (
                'evaluation_scope','reference_reconstruction_valid','object_position_m','object_rotation_rad',
                'object_max_position_m','object_max_rotation_rad','source_frames','source_objects',
                'source_duration_s','complete_source_coverage','physical_execution_verified')}
        if original.get('selected_result') is not None:
            item['selected_result_kind'] = 'offline_repair'
            item['repaired_main_path_complete'] = True
            item['first_attempt'] = dict(score=original['score'], peer_tracking_metrics=peer(original),
                physical_valid=(original.get('metrics') or {}).get('physical_valid'))
    return result


def object_loss_rows(rows):
    """Development curve from the independent original-object evaluator only."""
    out=[]
    for original in rows:
        row = selected_row(original)
        if row.get('task_kind') == 'reference_improvement':
            measured=row.get('metrics') or {}
            values=[measured.get(k) for k in ('object_position_m','object_rotation_rad')]
            valid=bool(row.get('score',{}).get('complete') and measured.get('complete_source_coverage')
                and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values))
            out.append(dict(source_id=row['source_id'],name=row['name'],available=valid,
                position_m=values[0] if valid else None,rotation_rad=values[1] if valid else None,
                program_ok=row.get('algorithm_returncode', row.get('returncode'))==0,physical_valid=None,task_success=None,
                evaluation_scope='reference_reconstruction_only',counts_as_new_source=False))
            continue
        peer=row.get('peer_metrics') or {}
        metrics=(peer.get('variants') or {}).get(peer.get('primary_variant'),{})
        valid=bool(peer.get('evaluation_complete') and peer.get('complete_parent')
                   and row.get('score',{}).get('complete'))
        values=[metrics.get(k) for k in ('dexagent_epos_m','dexagent_erot_rad')]
        valid &= all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values)
        out.append(dict(source_id=row['source_id'],name=row['name'],available=bool(valid),
            position_m=values[0] if valid else None,rotation_rad=values[1] if valid else None,
            program_ok=row.get('algorithm_returncode', row.get('returncode'))==0,physical_valid=(row.get('metrics') or {}).get('physical_valid'),
            task_success=None,counts_as_new_source=False))
    return out


def development_traces(task_output, role):
    """Read actual stage revisions and offline repair's programs and outcomes.

    This is a development-only public projection. It does not expose private
    score files, input bindings, final tests or writable execution capabilities.
    """
    if role not in ('reference','retarget','recovery'):
        raise ToolFeedbackError('Unknown development stage')
    folder=Path(task_output)/'stages'/role
    def public(value, *, schema=False, context=False):
        if isinstance(value,dict):
            return {k:public(v,schema=schema,context=context) for k,v in value.items()
                    if (schema or k not in ('input_sha256','image_paths','path'))
                    and not (context and (k.startswith('private_') or k in
                        ('answer_controls','perturbation_inverse','test_answers','evaluator_answers')))}
        if isinstance(value,list):return [public(v,schema=schema,context=context) for v in value]
        if isinstance(value,str) and (value.startswith('/') or '/data/' in value):
            return '[host artifact retained privately]'
        return value
    def session_evidence(session):
        item={}
        if session.is_file():
            value=json.loads(session.read_text())
            item.update(stage=value['stage'],status=value['status'],rounds=public([
                {k:r[k] for k in ('round','program','execution') if k in r} for r in value['rounds']]))
            # Reuse the actual task-stage API rather than make the RSI author
            # infer callable arguments from old programs or an invented stub.
            # A schema property called "path" is not a host-file capability.
            # These are definitions only: RSI receives no callable task tools.
            api={}
            for filename,key in (('TOOLS.json','tools'),('OUTPUT_CONTRACT.json','output_contract')):
                path=session.parent/filename
                if path.is_file():
                    api[key]=public(json.loads(path.read_text()),schema=True)
            context_path=session.parent/'CONTEXT.json'
            if context_path.is_file():
                # This is the task program's actual host-defined interface,
                # not private evaluation feedback or a guessed context stub.
                # Project declared stage fields only: future/private fields
                # must not acquire RSI visibility merely by appearing on disk.
                fields={
                    'role','prompt','frame_count','source_duration_s','image_size','intrinsics',
                    'calibration_source','depth_frames','depth_sources','optional_assets',
                    'world_calibration_supplied','observed_rgb_interval_s','authority',
                    'source_intervals','source_intent_kind','upstream_solution','active_hands',
                    'v2_retarget_conditioning','physical_thresholds','search_budget','search_mode',
                    'implemented_policy','available_generators','maximum_full_optimizations',
                    'remaining_reference_revisions','maximum_numerical_skill_calls',
                    'candidate_program_contract','interaction_skill_contract','selector_context','skill_context',
                    'round','task','evidence','actuators','retained_evidence','prior_repair_rounds',
                    'capabilities','mutable_objects','forbidden','initializer_contract',
                    'parent_robot_conditioning','original_initial_state','max_hypotheses',
                    'source_interaction_specification','estimated_hand_coverage','hand_estimation_frames',
                    'target_hand','scene_candidates','capability_status','maximum_full_rollouts',
                    'maximum_reference_candidates','maximum_robot_pose_solves','provided_reference',
                    'scene_reconstruction_capability','arena_ground','arena_ground_policy'}
                task_context=json.loads(context_path.read_text())
                api['context_example']=public({k:v for k,v in task_context.items() if k in fields},context=True)
                api['context_example_source_sha256']=digest(context_path)
                api['procedure_interface']=dict(entrypoint='run(context)',
                    arguments='run_experience(name, arguments) adds that arguments object as context.arguments to the current task context; declare its accepted fields and defaults in the entry conditions.',
                    return_value='Return a JSON object. Tool functions return their declared payload directly; run_experience itself returns ok/value/error. A recipe-returning helper must still have its recipe configured and numerically consumed.',
                    binding='This example is from one development task, not a template of answers. Bind hands, stage IDs, anchors, clocks and geometry from the current context and public tools; do not copy example identities or coordinates.',
                    permissions='Read-only interface evidence for authoring a later task program; no task tools become callable in RSI and no private evaluator or final-test input is included.')
            if api:
                from .session import PROGRAM_API
                api.update(program_language=PROGRAM_API,definitions_only=True,
                    task_tools_callable_in_rsi=False,
                    authority='Actual development-stage registry; future task capabilities are checked again on use')
                item['program_api']=api
        return item

    traces=[]
    for stage in sorted(p for p in folder.iterdir() if p.is_dir()) if folder.exists() else []:
        item=dict(revision=stage.name)
        delivery=next((stage/n for n in ('REFERENCE_DELIVERY.json','RETARGET_DELIVERY.json',
            'RECOVERY_DELIVERY.json') if (stage/n).exists()),None)
        if delivery:item['delivery']=public(json.loads(delivery.read_text()))
        item.update(session_evidence(stage/'session/SESSION.json'))
        repair_result=stage/'REPAIR_RESULT.json'
        if repair_result.is_file():
            item['offline_repair']=public(json.loads(repair_result.read_text()))
            rounds=[]
            for round_dir in sorted((stage/'rounds').glob('round_*')):
                evidence=dict(round=round_dir.name,**session_evidence(round_dir/'session/SESSION.json'))
                for dirname,key in (('hypotheses','hypotheses'),('recipes','search_recipes')):
                    evidence[key]=[public(json.loads(p.read_text())) for p in sorted((round_dir/dirname).glob('*.json'))]
                initializers=[]
                for result_path in sorted((round_dir/'programs').glob('*/RESULT.json')):
                    result=json.loads(result_path.read_text())
                    code=result_path.parent/'program.py'
                    if not code.is_file() or digest(code)!=result['program_sha256']:
                        raise ValueError('Recorded offline initializer program changed')
                    initializers.append(dict(program=code.read_text(),program_sha256=digest(code),
                        execution=public(result)))
                evidence['initializer_programs']=initializers
                rounds.append(evidence)
            item['offline_rounds']=rounds
        diagnosis=stage/'RECOVERY_DIAGNOSIS.json'
        if diagnosis.exists():item['recovery_diagnosis']=public(json.loads(diagnosis.read_text()))
        programs=[]
        for path in sorted((stage/'programs').glob('*/PROGRAM.json')):
            value=json.loads(path.read_text())
            code=path.parent/'program.py'
            if not code.is_file() or digest(code)!=value['program_sha256']:
                raise ValueError('Recorded development program changed')
            programs.append(public(value))
        if programs:item['programs']=programs
        procedures=[]
        for path in sorted((stage/'experience_calls').glob('call_*/RESULT.json')):
            value=json.loads(path.read_text())
            for filename,key in (('program.py','program_sha256'),('CONTEXT.json','context_sha256'),
                                 ('OUTPUT_CONTRACT.json','output_contract_sha256')):
                if digest(path.parent/filename)!=value[key]:
                    raise ValueError('Recorded development procedure changed')
            call=path.parent/'EXPERIENCE_CALL.json'
            procedures.append(public(dict(value,procedure=json.loads(call.read_text()) if call.exists() else None)))
        if procedures:item['procedure_calls']=procedures
        if len(item)>1:traces.append(item)
    return traces


def _improve(plan_path, output, *, resume_baseline=None, resume_submitted_candidate=None, development_experience=None, baseline_retries=None):
    plan_path, output=Path(plan_path).resolve(),Path(output).resolve()
    plan=json.loads(plan_path.read_text()); validate_plan(plan)
    if plan.get('mode') in ('solver_improvement', 'reference_improvement', 'pipeline_improvement'):
        from .solver_improvement import improve_solver
        return improve_solver(plan_path, output, plan, resume_baseline=resume_baseline,
                              resume_submitted_candidate=resume_submitted_candidate, development_experience=development_experience, baseline_retries=baseline_retries)
    if development_experience is not None or baseline_retries is not None:
        raise ValueError('Development teachers and interface retries require the five-round solver mode')
    if resume_baseline is not None or resume_submitted_candidate is not None:
        raise ValueError('Baseline host continuation is only supported by the five-round solver mode')
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    frozen={str(plan_path):digest(plan_path),str(Path(plan['base_release']).resolve()):digest(plan['base_release'])}
    frozen.update(source_manifest_inputs(plan))
    for split in ('development','validation','test'):
        for task in plan[split]:
            path=Path(task['task_plan']).resolve(); frozen[str(path)]=digest(path)
            source=Path(json.loads(path.read_text())['reference_plan']).resolve()
            frozen[str(source)]=digest(source)
    write(output/'INPUTS.json',dict(input_sha256=frozen,plan=plan))
    base=load(plan['base_release']); candidates={}; trials={}; validations={}; candidate_rows={}; proposed=0
    search_modes={json.loads(Path(t['task_plan']).read_text()).get('retarget_options',{}).get('search_mode','stock')
                  for split in ('development','validation','test') for t in plan[split]}
    active_kinds=['procedure'] if search_modes=={'stock'} else ['procedure','selector','skill']

    def frozen_check():
        if any(digest(p)!=h for p,h in frozen.items()):
            raise RuntimeError('RSI base, splits, protocol or budgets changed')

    # Baseline is not silently borrowed from differently configured archived runs.
    resource_kwargs={'resources':plan['resources']} if 'resources' in plan else {}
    baseline=run_batch(plan['development'],plan['base_release'],output/'baseline/development',development=True,**resource_kwargs)
    baseline_validation=None
    iterations=[dict(iteration=0,kind='baseline',object_loss=object_loss_rows(baseline))]
    def save_iterations():
        write(output/'ITERATIONS.json',dict(metric_reference='Immutable original object GT; actual full execution',
            iterations=iterations,raw_order_retained=True,monotonic_improvement_claimed=False,
            source_denominator=len({t['source_id'] for t in plan['development']}),
            maximum_total_iterations=1+plan['max_candidates'],test_feedback_included=False))
    save_iterations()

    def propose(entries, explanation, parent_handle=None):
        nonlocal proposed
        frozen_check()
        if not explanation.strip() or proposed>=plan['max_candidates']:
            raise ToolFeedbackError('Revision explanation required and candidate budget is fixed')
        for entry in entries:
            if entry['role'] not in ('reference','retarget','recovery'):
                raise ToolFeedbackError('Evaluator and host code are not mutable experience')
            if entry['kind'] not in active_kinds:
                raise ToolFeedbackError('The frozen stock-search tasks do not execute selector/skill proposals; improve a procedure without changing search')
        if parent_handle is not None and (parent_handle not in trials or trials[parent_handle].get('status')=='running'):
            raise ToolFeedbackError('A revision parent must have actual completed development feedback')
        handle=f'candidate_{proposed:03d}'; proposed+=1
        parent=candidates[parent_handle] if parent_handle is not None else plan['base_release']
        path=materialize(entries,output/'candidates'/handle,parent=parent)
        content=load(path,allow_candidate=True)['content_sha256']
        if content==base['content_sha256'] or any(load(p,allow_candidate=True)['content_sha256']==content for p in candidates.values()):
            raise ToolFeedbackError('Unchanged/duplicate candidate cannot redraw validation')
        candidates[handle]=path
        write(path.parent/'RATIONALE.json',dict(explanation=explanation,parent_sha256=digest(parent),parent_handle=parent_handle))
        return dict(handle=handle,content_sha256=content,merged_program_count=len(load(path,allow_candidate=True)['entries']))

    def inspect_development(task_index, role, handle=None):
        """Only public program and feedback traces from the modification split."""
        frozen_check()
        if handle is not None and handle not in candidate_rows:
            raise ToolFeedbackError('Only an actually evaluated development candidate is readable')
        rows = baseline if handle is None else candidate_rows[handle]
        return dict(task_name=rows[task_index]['name'],handle=handle,
            feedback=public_feedback([rows[task_index]])[0],
            object_loss=object_loss_rows([rows[task_index]])[0],
            traces=development_traces(rows[task_index]['task_output'],role))

    def evaluate_candidate(handle):
        frozen_check()
        if handle not in candidates or handle in trials:
            raise ToolFeedbackError('Unknown or already evaluated candidate; retain its first results')
        trials[handle]=dict(status='running')
        rows=run_batch(plan['development'],candidates[handle],output/'development'/handle,development=True,**resource_kwargs)
        candidate_rows[handle]=rows
        feedback=compare(baseline,rows,plan['metrics'])
        trials[handle]=feedback
        write(output/'development'/handle/'COMPARISON.json',feedback)
        iterations.append(dict(iteration=len(iterations),kind='candidate',handle=handle,
            content_sha256=load(candidates[handle],allow_candidate=True)['content_sha256'],
            object_loss=object_loss_rows(rows),comparison_to_baseline=feedback))
        save_iterations()
        return dict(feedback,development_feedback=public_feedback(rows),object_loss=object_loss_rows(rows))

    def validate_candidate(handle):
        nonlocal baseline_validation
        frozen_check()
        if handle not in trials or handle in validations:
            raise ToolFeedbackError('Development comparison must precede one merged-system validation')
        validations[handle]=dict(status='running',accepted=False)
        if baseline_validation is None:
            baseline_validation=run_batch(plan['validation'],plan['base_release'],output/'baseline/validation',development=True,**resource_kwargs)
        rows=run_batch(plan['validation'],candidates[handle],output/'validation'/handle,development=True,**resource_kwargs)
        gate=compare(baseline_validation,rows,plan['metrics'])
        gate['accepted'] = bool(gate['accepted'] and trials[handle]['non_regression'])
        gate.update(candidate_content_sha256=load(candidates[handle],allow_candidate=True)['content_sha256'],
            merged_system_validated=True, development_comparison=trials[handle],
            input_sha256={str(p):digest(p) for folder in (output/'validation'/handle, output/'baseline/validation',
                output/'development'/handle,output/'baseline/development') for p in folder.rglob('RESULT.json')},
            final_test_used_for_revision=False, plan_sha256=digest(plan_path))
        validations[handle]=gate
        write(output/'validation'/handle/'VALIDATION.json',gate)
        return {k:gate[k] for k in ('accepted','non_regression','strict_improvement','source_denominator','paired')}

    entry=obj(dict(name=dict(type='string',minLength=1),role=dict(enum=['reference','retarget','recovery']),
        kind=dict(enum=active_kinds),program=dict(type='string',minLength=1,maxLength=64000),
        explanation=dict(type='string',minLength=1),conditions=dict(type='string',minLength=1),
        dependencies=dict(type='array',uniqueItems=True,items=dict(type='string',minLength=1))))
    contract=obj(dict(state=dict(enum=['working','ready']),candidate=dict(type=['string','null']),explanation=dict(type='string')))

    def accept(value, seen):
        handle=value.get('candidate')
        if value['state']=='ready' and handle is None:
            return True,'No validated improvement is a valid research outcome; no release will be published.'
        return bool(value['state']=='ready' and validations.get(handle,{}).get('accepted')), 'A chosen candidate requires actual full-task merged-system validation.'

    write(output/'MODIFICATION_POLICY.json',dict(read_only=['Frozen base experience','Development evidence','Host metrics and source split'],
        mutable_objects=['Named program candidates for reference/retarget/recovery'],
        forbidden=['Final test access','Evaluator edits','Physics/budget edits','Self publication']))
    session=run(stage='rsi',context=dict(name=plan['name'],frozen_programs=base['entries'],
        development_feedback=public_feedback(baseline),metrics=plan['metrics'],candidate_budget=plan['max_candidates'],
        candidate_contract=entry,active_program_kinds=active_kinds,search_modes=sorted(search_modes),
        source_modes='RUA1 reuses complete provided references; its procedure tools are used only when reconstruction/correction is actually needed',
        unseen_test_available_to_agent=False),
        tools=[Tool('inspect_development','Read actual programs, tool calls and feedback of a baseline or evaluated candidate development task. Omit handle for baseline. Final-test traces and host paths are unavailable.',inspect_development,
            dict(type='object',properties=dict(task_index=dict(type='integer',minimum=0,maximum=len(baseline)-1),
                role=dict(enum=['reference','retarget','recovery']),handle=dict(type=['string','null'])),
                required=['task_index','role'],additionalProperties=False),dict(type='object')),
            Tool('propose_revision','Merge edits with the fixed base or an already evaluated parent_handle; unchanged programs persist. All candidates remain compared to the same baseline. Nothing self-publishes.',propose,
            dict(type='object',properties=dict(entries=dict(type='array',minItems=1,items=entry),
                explanation=dict(type='string',minLength=1),parent_handle=dict(type=['string','null'])),
                required=['entries','explanation'],additionalProperties=False),dict(type='object')),
            Tool('evaluate_candidate','Execute every declared development task through the same real full pipeline, retaining failures and cost.',evaluate_candidate,obj(dict(handle=dict(type='string'))),dict(type='object')),
            Tool('validate_candidate','Validate the exact merged candidate across every independent validation source; thresholds, source scope and denominator are frozen.',validate_candidate,obj(dict(handle=dict(type='string'))),dict(type='object'))],
        output_schema=contract,instructions='Improve transferable programs, not source-specific answers. Diagnose actual development failures and revise only their responsible program/skill. Preserve stage duties and data permissions. Use full pipeline feedback. Never change physical settings, task goals, budgets or metrics. Retain negative evidence; select no candidate if no validated improvement exists.',
        output=output/'session',accept=accept,image_records=lambda:[],image_paths=lambda handles:[],
        max_rounds=plan['max_rounds'],program_wall_s=plan['program_wall_s'])
    frozen_check()
    handle=session.get('value',{}).get('candidate') if session.get('status')=='stage_complete' else None
    published=None
    if handle is not None and validations[handle]['accepted']:
        published=materialize(load(candidates[handle],allow_candidate=True)['entries'],output/'release',
            parent=plan['base_release'],status='released',evidence=output/'validation'/handle/'VALIDATION.json')
    # Freeze the selection AFTER modification. A no-improvement outcome keeps
    # the existing released base; it cannot self-publish an unvalidated change.
    selected=published or Path(plan['base_release']).resolve()
    write(output/'SELECTION.json',dict(experience=str(selected),experience_sha256=digest(selected),
        kind='validated_new_release' if published else 'unchanged_base_release',
        model_session_status=session['status'],modification_session_closed=True,
        final_test_observed_by_modifying_agent=False))
    # Independent use remains an actual task batch, even when no new program
    # passed promotion. Its outcome never goes back to this revision session.
    test_rows=run_batch(plan['test'],selected,output/'independent_test',development=False,**resource_kwargs)
    result=dict(schema='dex-rua-rsi-cycle-v1',status='released' if published else 'no_validated_release',
        release=str(published) if published else None, model_session_status=session['status'],
        selected_experience=str(selected),new_experience_published=bool(published),
        independent_test_attempted=True,independent_test_expected=len(plan['test']),
        independent_test_recorded=len(test_rows),independent_test_complete=bool(len(test_rows)==len(plan['test'])
            and all(not r['returncode'] and r['score']['complete'] and r['score'].get('artifacts_complete') is not False for r in test_rows)),
        final_test_feedback_to_revision=False,
        wall_s=time.monotonic()-started, original_failures_retained=True)
    from .cost import record as record_cost
    try:
        result['cost']=record_cost(output,wall_s=result['wall_s'],scope='rsi_cycle_including_all_task_batches')
    except Exception as error:
        result['cost']=dict(wall_s=result['wall_s'],request_accounting_complete=False,
            token_accounting_complete=False,error_type=type(error).__name__)
    write(output/'RSI.json',result)
    return result


def improve(plan_path, output, *, resume_baseline=None, resume_submitted_candidate=None, development_experience=None, baseline_retries=None):
    # Render only after the modifying session has ended. The graph is a host
    # product and is never exposed through its revision tools or context.
    if resume_baseline is not None and resume_submitted_candidate is not None:
        raise ValueError('Choose one explicit host continuation')
    continuation=resume_baseline or resume_submitted_candidate
    lock = None
    owns_continuation = False
    try:
        if continuation is not None:
            import fcntl
            if resume_submitted_candidate:
                request=json.loads(Path(resume_submitted_candidate).read_text())
                if request.get('origin_campaign') and request.get('destination_campaign')==str(Path(output).resolve()):
                    Path(output).mkdir(parents=True,exist_ok=True)
            lock = (Path(output)/'host_continuation.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owns_continuation = True
        return _improve(plan_path, output, resume_baseline=resume_baseline,
                        resume_submitted_candidate=resume_submitted_candidate, development_experience=development_experience, baseline_retries=baseline_retries)
    finally:
        try:
            receipt=Path(output)/('HOST_SUBMISSION_CONTINUATION.json' if resume_submitted_candidate else 'HOST_CONTINUATION.json')
            if resume_submitted_candidate and json.loads(Path(resume_submitted_candidate).read_text()).get('schema')=='dex-rsi-completed-candidate-continuation-v1':
                receipt=Path(output)/'HOST_EVALUATION_CONTINUATION.json'
            if resume_submitted_candidate:
                number=json.loads(Path(resume_submitted_candidate).read_text()).get('development_round',1)
                if number>1:receipt=Path(output)/f'HOST_SUBMISSION_CONTINUATION_{number:02d}.json'
            admitted=(continuation is None or (owns_continuation and receipt.is_file()
                and json.loads(receipt.read_text()).get('receipt_sha256')==digest(continuation)))
            if admitted and (Path(output)/'INPUTS.json').exists():
                from .dataflow import rsi_view, render
                view = rsi_view(output)
                write(Path(output)/'DATAFLOW.json', view)
                render(view, Path(output)/'DATAFLOW.mmd')
        finally:
            if lock is not None:lock.close()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    continuation=p.add_mutually_exclusive_group()
    continuation.add_argument('--resume-submitted-candidate', help='Explicit host continuation of an already committed candidate after session failure; no model replay or invented ready')
    continuation.add_argument('--resume-baseline', help='Host-authorized receipt for attaching an interrupted r0; never reruns model replies')
    p.add_argument('--development-experience', help='Explicit sealed development teachers, available only to RSI program authors; no added evaluation samples')
    p.add_argument('--baseline-retries', help='Explicit authorized interface-failure recomputations; original r0 rows and costs remain immutable')
    a=p.parse_args();print(json.dumps(improve(a.plan,a.output,resume_baseline=a.resume_baseline,
                                            resume_submitted_candidate=a.resume_submitted_candidate, development_experience=a.development_experience,baseline_retries=a.baseline_retries)))
