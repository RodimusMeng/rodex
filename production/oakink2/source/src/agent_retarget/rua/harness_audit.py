"""Deterministic audit of public traces and existing acceptance receipts."""
from collections import Counter
import json
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def _arguments(call, first):
    args = call.get('args', [])
    return call.get('kwargs', {}).get(first, args[0] if args else None)


def grade_trace(session, expected_phases=()):
    """Use only recorded evidence. Unrecorded checks remain unknown."""
    phases_seen = set()
    checks = []
    followups = {}
    failed_dispatches = {}
    preflights = {}
    rebuttals = {}
    changed_decisions = {}
    timings = {}
    background = {}
    first_error = None
    tool_failures = {}
    dispatch_count = 0
    for round_row in session.get('rounds', []):
        execution = round_row.get('execution', {})
        for index, call in enumerate(execution.get('tool_calls', [])):
            tool = call['name']
            ref = dict(round=round_row['round'], tool_index=index, tool=tool,
                       call_id=call.get('call_id'))
            feedback = call.get('feedback', {})
            value = feedback.get('value', {})
            ok = feedback.get('ok')
            summary = timings.setdefault(tool, dict(calls=0, wall_s=0., measured_phase_s=Counter(),
                                                    calls_with_phase_timing=0))
            summary['calls'] += 1
            summary['wall_s'] += call.get('wall_s', 0)
            if call.get('timing_s'):
                summary['calls_with_phase_timing'] += 1
                summary['measured_phase_s'].update(call['timing_s'])
            if ok is False and first_error is None:
                first_error = dict(**ref, error=feedback.get('error'))
            if ok is False:
                key = (tool, feedback.get('error'))
                tool_failures.setdefault(key, []).append(ref)
            work = call.get('completed_job')
            dispatches = [(dispatch, ref, ok is False) for dispatch in call.get('dispatches', [])]
            if work and work['call_id'] not in background:
                background[work['call_id']] = work
                origin = dict(ref, call_id=work['call_id'], observed_at=ref['call_id'])
                dispatches.extend((dispatch, origin, work['status']=='failed')
                                  for dispatch in work.get('dispatches', []))
            for dispatch, dispatch_ref, failed in dispatches:
                dispatch_count += 1
                key = (dispatch['provider'], dispatch['exact_input'])
                if key in failed_dispatches:
                    checks.append(dict(rule='repeat_failed_exact_input', state='review',
                                       evidence=dispatch_ref, earlier_failure=failed_dispatches[key],
                                       provider=dispatch['provider']))
                if failed:
                    failed_dispatches.setdefault(key, dispatch_ref)
            if ok is not True or not isinstance(value, dict):
                continue
            if tool == 'read_source_operation':
                if isinstance(value.get('phase'), dict):
                    phases_seen.add(value['phase']['id'])
                phases_seen.update(node['phase']['id'] for node in value.get('nodes', []))
            if tool == 'prepare_operation_trial':
                preflights[value['preflight_id']] = value['candidate_reference_version']
                plan = _arguments(call, 'plan') or {}
                response = value.get('responds_to')
                if response and value.get('preflight_id') != response['trial_id']:
                    changed_decisions.setdefault(response['trial_id'], dict(evidence=ref,
                        preflight_id=value['preflight_id'], decision=response['decision']))
                affected = {spec['phase_id'] for spec in plan.get('phases', [])}
                if affected:
                    missing = sorted(affected-phases_seen)
                    checks.append(dict(rule='planned_phase_read', state='missing' if missing else 'pass',
                                       missing=missing, evidence=ref))
            if tool in ('request_operation_contact_images', 'assess_operation_contact_images'):
                query = _arguments(call, 'query')
                query = query if isinstance(query, dict) else {}
                event, objective = query.get('event_id'), query.get('objective_id')
                if event and objective:
                    if tool == 'request_operation_contact_images':
                        versions = {row.get('reference_version') for row in value.get('candidates', [])}
                        for version in versions:
                            key = (event, objective, version)
                            if key in followups:
                                followups[key]['followup'] = ref
                    if tool == 'assess_operation_contact_images':
                        counts = value.get('scale_group_counts', {})
                        if counts:
                            ready = all(counts.get(group, 0) >= 5
                                        for group in ('context', 'manipulation', 'contact_detail'))
                            checks.append(dict(rule='three_effective_scales', state='pass' if ready else 'pending',
                                               evidence=ref, counts=counts))
                            key = (event, objective, value.get('reference_version'))
                            deficient = [row for row in value.get('not_counted', [])
                                         if 'no_matching_actual_image_receipt' not in row['reasons']]
                            if not ready and deficient:
                                followups.setdefault(key, dict(evidence=ref, followup=None, resolved=None))
                            if ready and key in followups:
                                followups[key]['resolved'] = ref
            if tool == 'run_operation_trial':
                if value.get('earliest_failure') and value.get('preflight_id'):
                    rebuttals.setdefault(value['preflight_id'], ref)
                expected = preflights.get(value.get('preflight_id'))
                actual = value.get('reference_version')
                if expected and actual:
                    checks.append(dict(rule='trial_matches_preflight_version',
                                       state='pass' if expected == actual else 'mismatch',
                                       expected=expected, actual=actual, evidence=ref))
                checks.append(dict(rule='native_trial', state='pass' if value.get('ready') else 'needs_review',
                                   evidence=ref, reference_version=value.get('reference_version'),
                                   earliest_failure=value.get('earliest_failure')))
    for (event, objective, version), row in followups.items():
        checks.append(dict(rule='follow_up_incomplete_views', event=event, objective=objective,
                           reference_version=version,
                           state='pass' if row['resolved'] or row['followup'] else 'pending', **row))
    for trial, first in rebuttals.items():
        change = changed_decisions.get(trial)
        checks.append(dict(rule='first_refutation_to_changed_decision', preflight_id=trial,
                           state='pass' if change else 'unrecorded', first=first, changed_decision=change,
                           rounds=change['evidence']['round'] - first['round'] if change else None))
    if expected_phases:
        missing = sorted(set(expected_phases)-phases_seen)
        checks.append(dict(rule='required_phase_read', state='missing' if missing else 'pass',
                           missing=missing, seen=sorted(phases_seen)))
    return dict(stage=session.get('stage'), stage_status=session.get('status'),
                rounds=len(session.get('rounds', [])), first_tool_error=first_error,
                failed_tool_calls=sum(len(rows) for rows in tool_failures.values()),
                repeated_tool_errors=[dict(tool=tool,error=error,calls=rows)
                                      for (tool,error),rows in tool_failures.items() if len(rows)>1],
                phase_ids_read=sorted(phases_seen), checks=checks,
                check_counts=dict(Counter(row['state'] for row in checks)),
                dispatch_records=dispatch_count, tool_timings=timings,
                observed_background_jobs=list(background.values()))


def grade_native_outcome(result, *, kinematic_publication_verified=None):
    """Describe the independent verdicts without changing production acceptance."""
    execution = result.get('execution') or {}
    review = result.get('source_review') or {}
    return dict(kinematic_publication_verified=kinematic_publication_verified,
                full_source_coverage=execution.get('full_source_coverage'),
                independently_replayed=execution.get('independently_replayed'),
                physical_valid=execution.get('physical_valid'),
                source_review_outcome=review.get('outcome'),
                operation_status=result.get('operation_status'),
                execution_failure=execution.get('failure'),
                operation_rounds=[{key: row[key] for key in ('reference_version', 'earliest_failure', 'ready')
                                   if key in row} for row in result.get('operation_rounds', [])])


def compare_expert(checks, expert):
    """Compare independently labelled rules at exact archived tool locations."""
    automatic = {(row['rule'], row.get('evidence', {}).get('round'),
                  row.get('evidence', {}).get('tool_index')): row['state'] for row in checks}
    return [dict(row, automatic_state=automatic.get((row['rule'], row.get('round'), row.get('tool_index'))))
            for row in expert]


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--phase', action='append', default=[])
    parser.add_argument('--native-outcome', type=Path)
    parser.add_argument('--expert-labels', type=Path)
    args = parser.parse_args()
    grade = grade_trace(_read(args.session), args.phase)
    if args.native_outcome:
        grade['outcome'] = grade_native_outcome(_read(args.native_outcome))
    if args.expert_labels:
        grade['expert_comparison'] = compare_expert(grade['checks'], _read(args.expert_labels))
    print(json.dumps(grade, indent=2, ensure_ascii=False))
