"""Host-only G0..G5 display from existing RSI measurements; no task execution.

The last attempted G5, accepted parent and merged/released library are distinct.
Partial batches retain the planned denominator. Missing losses stay missing.
"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import math
import os

from agent_retarget.rgbd.visual_evidence import write


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def comparison(output, plan=None):
    output = Path(output).resolve()
    evidence = {}
    warnings = []

    def read(path, default=None):
        path = Path(path)
        if not path.is_file():
            return default
        raw = path.read_bytes()
        value = json.loads(raw)
        evidence[str(path)] = hashlib.sha256(raw).hexdigest()
        return value

    inputs = read(output/'INPUTS.json', {})
    plan = plan if plan is not None else inputs['plan']
    tasks = plan['development']
    keys = [(t['name'], t['source_id']) for t in tasks]
    if len(keys) != len(set(keys)):
        raise ValueError('RSI display requires the actual unique named task denominator')
    iterations = read(output/'ITERATIONS.json', {})
    recorded = {row['iteration']: row for row in iterations.get('iterations', [])}

    def cost_totals(costs, expected):
        result = {}
        for field in ('speculative_microsteps', 'executed_microsteps', 'model_requests', 'model_latency_s'):
            known = [_number(c.get(field)) for c in costs if isinstance(c, dict)]
            result[field] = dict(known_sum=sum(v for v in known if v is not None) if any(v is not None for v in known) else None,
                                 reported_tasks=sum(v is not None for v in known), expected_tasks=expected)
        return result

    effective_path = output/'baseline/EFFECTIVE_BASELINE.json'
    effective = read(effective_path)
    retry_records = []
    if effective is not None:
        if (effective.get('schema') != 'dex-rsi-effective-baseline-v1'
                or [(r.get('name'), r.get('source_id')) for r in effective.get('rows', [])] != keys
                or effective.get('expected') != len(tasks)
                or effective.get('source_denominator') != len({t['source_id'] for t in tasks})
                or effective.get('original_batch_preserved') is not True
                or effective.get('quality_based_selection') is not False):
            raise ValueError('Effective baseline must retain the exact full named denominator/order without quality selection')
        manifest = Path(effective['interface_retry_manifest']).resolve()
        read(manifest)
        if evidence.get(str(manifest)) != effective['interface_retry_manifest_sha256']:
            raise ValueError('Effective baseline retry manifest changed')
        for row in effective['rows']:
            retry = row.get('baseline_interface_retry')
            if retry is None:
                continue
            if (retry.get('counts_as_independent_source') is not False
                    or retry.get('manifest_sha256') != effective['interface_retry_manifest_sha256']):
                raise ValueError('Interface retry must remain bound to its declared same-source replacement')
            for key in ('first_result', 'retry_result'):
                path = Path(retry[key]).resolve()
                measured = read(path)
                if (evidence.get(str(path)) != retry[key+'_sha256']
                        or (measured.get('name'), measured.get('source_id')) != (row['name'], row['source_id'])):
                    raise ValueError('Effective baseline first/retry evidence changed')
            retry_records.append(dict(name=row['name'], source_id=row['source_id'], **retry))

    def batch_view(folder, loss_rows=(), *, batch_override=None):
        batch = read(output/folder/'BATCH.json', {}) if batch_override is None else batch_override
        rows = {}
        for row in batch.get('rows', []):
            key = (row.get('name'), row.get('source_id'))
            if key not in keys or key in rows:
                warnings.append('Unmatched or duplicated batch row: '+str(output/folder))
                continue
            rows[key] = row
        losses = {(r.get('name'), r.get('source_id')): r for r in loss_rows}
        progress = {(r.get('name'), r.get('source_id')): r for r in batch.get('progress', [])}
        result = []
        for task, key in zip(tasks, keys):
            original = rows.get(key)
            row = original
            if row is not None:
                from .rsi import selected_row
                from .postprocessing_repair import recover_postprocessing,recover_cost_reconstruction
                if row.get('task_output') and row.get('task_result'):
                    _, repaired_inputs = recover_postprocessing(row)
                    evidence.update(repaired_inputs)
                    _, cost_inputs = recover_cost_reconstruction(row)
                    evidence.update(cost_inputs)
                row = selected_row(row)
            loss = losses.get(key, {})
            position = rotation = None
            complete = False
            program_ok = physical = program_error = None
            state = progress.get(key, {}).get('state', 'pending')
            if row is not None:
                complete = bool(row.get('score', {}).get('complete'))
                program_ok = row.get('algorithm_returncode', row.get('returncode')) == 0
                measured = row.get('metrics') or {}
                physical = measured.get('physical_valid')
                if row.get('task_kind') == 'reference_improvement':
                    available = complete and measured.get('complete_source_coverage')
                    values = [measured.get(k) for k in ('object_position_m', 'object_rotation_rad')]
                else:
                    peer = row.get('peer_metrics') or {}
                    values = (peer.get('variants') or {}).get(peer.get('primary_variant'), {})
                    values = [values.get(k) for k in ('dexagent_epos_m', 'dexagent_erot_rad')]
                    available = complete and peer.get('evaluation_complete') and peer.get('complete_parent')
                if available and all(_number(v) is not None and v >= 0 for v in values):
                    position, rotation = map(float, values)
                # A task-level unsuccessful verdict can deliberately exit 1.
                # Distinguish that from an executor/transport/publication fault.
                status = str(row.get('status', ''))
                semantic_exit = complete and status in ('retarget_failed', 'task_failed', 'source_inconsistent')
                program_error = bool(row.get('publication_error_type') or
                    any(word in status for word in ('infrastructure', 'transport_error', 'execution_error')) or
                    (not program_ok and not semantic_exit))
                state = ('program_error' if program_error else 'physical_invalid' if physical is False
                         else 'complete_stage_failed' if semantic_exit else 'complete' if complete
                         else 'execution_incomplete')
            elif loss:
                # ITERATIONS is the host's frozen independent-evaluator projection.
                if loss.get('available') and all(_number(loss.get(k)) is not None and loss[k] >= 0 for k in ('position_m', 'rotation_rad')):
                    position, rotation = loss['position_m'], loss['rotation_rad']
                    complete = True
                program_ok, physical = loss.get('program_ok'), loss.get('physical_valid')
                state = ('nonzero_exit_unclassified' if program_ok is False else 'physical_invalid' if physical is False
                         else 'complete' if complete else 'measurement_unavailable')
            item = dict(name=task['name'], source_id=task['source_id'], state=state,
                        position_m=position, rotation_rad=rotation, complete=complete,
                        program_ok=program_ok, physical_valid=physical, task_success=None,
                        program_error=program_error,
                        loss_available=position is not None and rotation is not None,
                        returncode=row.get('returncode') if row else None,
                        algorithm_returncode=row.get('algorithm_returncode', row.get('returncode')) if row else None,
                        postprocessing_repair=row.get('postprocessing_repair') if row else None,
                        cost=row.get('cost') if row else None,
                        cost_reconstruction=row.get('cost_reconstruction') if row else None,
                        task_wall_s=_number(original.get('wall_s')) if original else None,
                        task_result=original.get('task_result') if original else None,
                        baseline_interface_retry=original.get('baseline_interface_retry') if original else None)
            result.append(item)
        measured = [r for r in result if r['loss_available']]
        costs = [r['cost'] for r in result if isinstance(r['cost'], dict)]
        cost = cost_totals(costs, len(tasks))
        walls = [r['task_wall_s'] for r in result if r['task_wall_s'] is not None]
        return dict(folder=folder, rows=result, expected_tasks=len(tasks),
            complete_tasks=sum(r['complete'] for r in result), program_errors=sum(r['program_error'] is True for r in result),
            measured_tasks=len(measured),
            observed_mean_position_m=sum(r['position_m'] for r in measured)/len(measured) if measured else None,
            observed_mean_rotation_rad=sum(r['rotation_rad'] for r in measured)/len(measured) if measured else None,
            means_cover_full_denominator=len(measured) == len(tasks), cost=cost,
            sum_task_wall_s=sum(walls) if walls else None,
            task_wall_reported_count=len(walls), wall_interpretation='Sum of task durations, not parallel campaign elapsed time')

    generations = []
    for n in range(6):
        folder = 'baseline/development' if n == 0 else f'development/candidate_{n:03d}'
        row = recorded.get(n, {})
        generations.append(dict(generation=n, label=f'G{n}',
            adopted_as_next_parent=row.get('adopted_as_next_parent') if n else True,
            content_sha256=row.get('content_sha256'),
            **batch_view(folder, row.get('object_loss', []))))
    raw_baseline = batch_view('baseline/development')
    if effective is not None:
        generations[0].update(batch_view('baseline/EFFECTIVE_BASELINE.json', batch_override=effective))
    delta = []
    for before, after in zip(generations[0]['rows'], generations[5]['rows']):
        available = before['loss_available'] and after['loss_available']
        delta.append(dict(name=before['name'], source_id=before['source_id'], available=available,
            delta_position_m=after['position_m']-before['position_m'] if available else None,
            delta_rotation_rad=after['rotation_rad']-before['rotation_rad'] if available else None,
            g0_state=before['state'], g5_state=after['state']))
    accepted = max((r['iteration'] for r in recorded.values() if r.get('adopted_as_next_parent')), default=0)
    selection = read(output/'SELECTION.json')
    terminal = read(output/'RSI.json')
    merged = batch_view('merged_development') if (output/'merged_development/BATCH.json').exists() else None
    return dict(schema='dex-rsi-generation-comparison-v1', host_only=True, name=plan.get('name'),
        mode=plan.get('mode'), metric_reference=iterations.get('metric_reference', 'Immutable original object GT'),
        expected_tasks=len(tasks), source_denominator=len({t['source_id'] for t in tasks}),
        generations=generations, g5_minus_g0=delta, accepted_parent_generation=accepted,
        raw_baseline=raw_baseline,
        baseline_authority=dict(kind='effective_interface_retry' if effective is not None else 'original_r0',
            effective_baseline=str(effective_path) if effective is not None else None,
            pending_interface_repair=effective is None and (output/'infrastructure_retries').exists(),
            partial_retry_mixing=False, original_r0_preserved=True, quality_based_selection=False),
        interface_retry_overhead=dict(rows=retry_records,
            first_interface_cost=cost_totals([r.get('first_cost') for r in retry_records], len(retry_records)),
            first_interface_wall_s=sum(r['first_wall_s'] for r in retry_records)
                if retry_records and all(_number(r.get('first_wall_s')) is not None for r in retry_records) else None,
            algorithm_comparison='G0 uses each selected row actual cost; original discarded interface work is separate overhead'),
        merged_development=merged, final_library_selection=selection,
        campaign_status=(terminal or {}).get('status', 'pending_or_running'), campaign_cost=(terminal or {}).get('cost'),
        semantics=dict(g5_is_fixed_fifth_candidate=True, best_of_selection=False,
            merged_is_not_g5=True, monotonic_improvement_claimed=False, failures_retained=True,
            incomplete_losses_filled_with_zero=False, development_only=True,
            task_success_inferred_from_tracking=False, validation_and_test_feedback_included=False),
        warnings=warnings, input_sha256=evidence)


def render(value):
    esc = lambda x: html.escape(str(x))
    num = lambda x, scale=1: '—' if x is None else f'{x*scale:.4f}'
    def cell(row):
        return (f'{num(row["position_m"], 1000)} / {num(row["rotation_rad"])}'
                f'<small>{esc(row["state"])}</small>')
    generations = value['generations']
    header = ''.join('<th>'+g['label']+'</th>' for g in generations)
    curves = []
    paired = []
    authority = value['baseline_authority']
    baseline_html = '<h2>Baseline identity and interface retries</h2><p>'
    if authority['kind'] == 'effective_interface_retry':
        baseline_html += 'G0 uses the complete host-bound effective baseline. The declared interface retries replace their original rows irrespective of better or worse scores; the original r0 remains below.'
        baseline_html += '</p><table><tr><th>Case</th><th>Original r0 mm / rad</th><th>Effective G0 mm / rad</th></tr>'
        for original, current in zip(value['raw_baseline']['rows'], generations[0]['rows']):
            baseline_html += '<tr><th>'+esc(original['name'])+'</th><td>'+cell(original)+'</td><td>'+cell(current)+'</td></tr>'
        baseline_html += '</table><p>Discarded original interface computation is separate from G0 algorithm cost.</p><table><tr><th>Retried case</th><th>Original wall seconds</th><th>Retry wall seconds</th><th>Cumulative computation seconds</th></tr>'
        for retry in value['interface_retry_overhead']['rows']:
            baseline_html += '<tr><th>'+esc(retry['name'])+'</th><td>'+num(retry.get('first_wall_s'))+'</td><td>'+num(retry.get('retry_wall_s'))+'</td><td>'+num((retry.get('experiment_total') or {}).get('cumulative_computation_wall_s'))+'</td></tr>'
        baseline_html += '</table>'
    else:
        baseline_html += ('Original r0 is displayed while the declared interface repair is pending. No partial retry results have been substituted into G0.'
                          if authority['pending_interface_repair'] else 'G0 currently uses the original r0 batch. No interface replacement has been applied.')+'</p>'
    for i, task in enumerate(generations[0]['rows']):
        label = esc(task['name'])+'<small>'+esc(task['source_id'])+'</small>'
        curves.append('<tr><th>'+label+'</th>'+''.join('<td>'+cell(g['rows'][i])+'</td>' for g in generations)+'</tr>')
        change = value['g5_minus_g0'][i]
        paired.append('<tr><th>'+label+'</th><td>'+cell(generations[0]['rows'][i])+'</td><td>'+cell(generations[5]['rows'][i])+'</td><td>'+
                      num(change['delta_position_m'], 1000)+' / '+num(change['delta_rotation_rad'])+'</td></tr>')
    costs = []
    for g in generations:
        observed = f'{g["measured_tasks"]}/{value["expected_tasks"]}'
        cost = g['cost']
        def count(k):
            v = cost[k]
            return f'{v["known_sum"]:g} <small>{v["reported_tasks"]}/{v["expected_tasks"]} tasks reported</small>' if v['reported_tasks'] else '—'
        costs.append('<tr><th>'+g['label']+'</th><td>'+str(g['complete_tasks'])+'/'+str(value['expected_tasks'])+'</td><td>'+str(g['program_errors'])+'</td><td>'+observed+'</td><td>'+num(g['observed_mean_position_m'],1000)+' / '+num(g['observed_mean_rotation_rad'])+'</td><td>'+count('speculative_microsteps')+'</td><td>'+count('executed_microsteps')+'</td><td>'+count('model_requests')+'</td><td>'+num(g['sum_task_wall_s'])+'</td></tr>')
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>RSI G0–G5</title><style>body{font:15px system-ui;margin:28px;line-height:1.5;color:#17323b}table{border-collapse:collapse;width:100%;margin:14px 0 30px}td,th{border:1px solid #d6e0e3;padding:9px;text-align:left;vertical-align:top}small{display:block;color:#60727b;font-size:11px;overflow-wrap:anywhere}th{background:#f0f5f5}p{max-width:1100px}.scroll{overflow:auto}</style><h1>'+esc(value['name'])+'</h1><p>Original object GT: Epos (mm) / Erot (rad). G0 is the frozen baseline; G1–G5 are actual candidate rounds. Missing results remain pending. Recorded errors retain their measured losses but are not successful program completions. Tracking is not a functional-success label.</p><p>Campaign: '+esc(value['campaign_status'])+' · tasks '+str(value['expected_tasks'])+' · sources '+str(value['source_denominator'])+' · accepted parent G'+str(value['accepted_parent_generation'])+'. Final merged/released selection is separate from G5. No monotonic loss decrease is claimed.</p><h2>Per-case raw generations</h2><div class="scroll"><table><tr><th>Case / source</th>'+header+'</tr>'+''.join(curves)+'</table></div><h2>G5 beside G0</h2><table><tr><th>Case / source</th><th>G0</th><th>G5</th><th>G5 − G0 (mm / rad)</th></tr>'+''.join(paired)+'</table><h2>Coverage and measured cost</h2><p>Observed means cover only the displayed measured count; incomplete batches are not full-cohort means. Missing costs are not zero. Task-duration sums are not parallel campaign wall time. Failed branches remain in the original task cost ledgers.</p><div class="scroll"><table><tr><th>Round</th><th>Complete</th><th>Program errors</th><th>Measured / planned</th><th>Observed mean mm / rad</th><th>Candidate microsteps</th><th>Execution microsteps</th><th>Model calls</th><th>Σ task wall seconds</th></tr>'+''.join(costs)+'</table></div><h2>Separate merged / released outcome</h2><pre>'+esc(json.dumps(dict(merged_development=value['merged_development'],final_library_selection=value['final_library_selection'],campaign_cost=value['campaign_cost']),ensure_ascii=False,indent=2))+'</pre><p><a href="RSI_COMPARISON.json">Measured data and source hashes</a> · <a href="ITERATIONS.json">Raw iteration record</a> · <a href="DATAFLOW.json">Stage dataflow</a></p></html>'

    return page.replace('<h2>Per-case raw generations</h2>', baseline_html+'<h2>Per-case raw generations</h2>')

def publish_comparison(output, plan=None):
    output = Path(output).resolve()
    value = comparison(output, plan)
    write(output/'RSI_COMPARISON.json', value)
    path = output/'RSI_COMPARISON.html'
    temporary = path.with_suffix('.html.partial')
    temporary.write_text(render(value))
    os.replace(temporary, path)
    return output/'RSI_COMPARISON.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rsi', type=Path, required=True)
    print(publish_comparison(parser.parse_args().rsi))
