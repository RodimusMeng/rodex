"""Whole-task/cycle accounting from actual receipts, without model or GPU IO.

Wall time is inclusive. Model and solver counters are attributed components,
not durations to add to that inclusive time. Missing legacy usage stays unknown.
"""
from pathlib import Path
import json
import math

from agent_retarget.common import digest, dump


def _number(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def _usage(request):
    value = request.get('usage') or {}
    if ('total_tokens' not in value
            and all(type(value.get(key)) is int and value[key] >= 0 for key in ('input_tokens','output_tokens'))):
        return dict(value,total_tokens=value['input_tokens']+value['output_tokens'])
    return value


def cache_accounting(requests):
    """Normalize caches separately from input totals. A missing field stays unknown."""
    totals = dict(cache_read_input_tokens=0, cache_write_input_tokens=0,
                  ordinary_input_tokens=0, non_read_input_tokens=0)
    observed = {key: 0 for key in totals}
    requests = list(requests)
    for request in requests:
        usage = _usage(request)
        details = usage.get('input_tokens_details') or {}
        reads = usage.get('cached_input_tokens', details.get('cached_tokens'))
        writes = usage.get('cache_write_input_tokens', details.get('cache_write_tokens'))
        total = usage.get('input_tokens')
        if type(total) is not int or total < 0:
            continue
        known_read = type(reads) is int and 0 <= reads <= total
        known_write = type(writes) is int and 0 <= writes <= total
        if known_read and known_write and reads + writes > total:
            continue
        values = {}
        if known_read:
            values.update(cache_read_input_tokens=reads, non_read_input_tokens=total - reads)
        if known_write:
            values['cache_write_input_tokens'] = writes
        if known_read and known_write:
            values['ordinary_input_tokens'] = total - reads - writes
        for key, value in values.items():
            totals[key] += value
            observed[key] += 1
    return dict(total={key: value if observed[key] == len(requests) else None for key, value in totals.items()},
                known_subtotal=totals, requests_with_counter=observed, identified_requests=len(requests))


def aggregate_attempts(receipts, output):
    """Account explicit, sealed recomputations without rescoring any attempt.

    Receipt paths and hashes are host-selected. Request identities deduplicate
    reused replies, whereas wall costs count every computation, including
    interruption. A sum of attempt durations is not elapsed time or GPU-hours.
    """
    if not receipts:raise ValueError('At least one sealed attempt cost is required')
    evidence={};requests={};rows=[];request_complete=True;tokens_complete=True
    for name,signature in receipts.items():
        path=Path(name).resolve()
        if str(path) in evidence:raise ValueError('An attempt cost cannot be counted twice')
        if digest(path)!=signature:raise ValueError('Attempt cost receipt changed')
        evidence[str(path)]=signature
        value=json.loads(path.read_text())
        if value.get('schema')!='dex-rua-cost-v1':raise ValueError('Unsupported attempt cost')
        summary=value['summary'];local_requests=set()
        for item,expected in value['input_sha256'].items():
            item=Path(item).resolve()
            if digest(item)!=expected:raise ValueError('Underlying attempt cost evidence changed')
            evidence[str(item)]=expected
            if item.parent.name!='requests':continue
            request=json.loads(item.read_text());uid=request['request_uid']
            if uid in requests and requests[uid]!=request:raise ValueError('Conflicting reused request receipts')
            requests[uid]=request;local_requests.add(uid)
        request_complete &= bool(summary['request_accounting_complete'] and
            len(local_requests)==summary['identified_model_requests'])
        tokens_complete &= bool(summary['token_accounting_complete'])
        # A killed solver may have no terminal EXECUTION report. Its zero
        # report subtotal does not establish zero computation.
        counters_complete=summary['execution_reports']>0
        rows.append(dict(cost_receipt=str(path),wall_s=summary['wall_s'],
            identified_model_requests=len(local_requests),
            speculative_microsteps=summary['speculative_microsteps'] if counters_complete else None,
            executed_microsteps=summary['executed_microsteps'] if counters_complete else None))
    keys=('input_tokens','output_tokens','total_tokens');known={k:0 for k in keys}
    for request in requests.values():
        usage=_usage(request)
        valid=all(type(usage.get(k)) is int and usage[k]>=0 for k in keys)
        tokens_complete &= valid
        if valid:
            for key in keys:known[key]+=usage[key]
    def total(key):
        vals=[r[key] for r in rows]
        return sum(vals) if all(_number(v) for v in vals) else None
    value=dict(schema='dex-rua-attempt-cost-aggregate-v1',attempts=rows,
        summary=dict(computations=len(rows),cumulative_attempt_wall_s=total('wall_s'),
            model_requests=len(requests) if request_complete else None,
            model_tokens=known if request_complete and tokens_complete else None,
            identified_model_requests=len(requests),known_token_subtotal=known,
            cache_usage=cache_accounting(requests.values()),
            speculative_microsteps=total('speculative_microsteps'),executed_microsteps=total('executed_microsteps')),
        input_sha256=evidence,unknown_costs_are_not_zero=True,
        scope='All explicitly bound computations; reused model requests counted once. '
            'Cumulative attempt wall time is not elapsed time or GPU-hours; cached preparation remains separate.',
        scientific_scores_modified=False,additional_independent_samples=0)
    dump(output,value)
    return value


def record_recomputation(case):
    """Publish the host-declared same-source recomputation lineage, if present."""
    case=Path(case).resolve();lineage=case/'provenance/BACKEND_RECOMPUTE.json'
    if not lineage.is_file():return None
    value=json.loads(lineage.read_text())
    if (Path(value['case']).resolve()!=case or value['scientific_source_increment']!=0
            or value['repair'] or value['new_seed']):
        raise ValueError('Recomputation costs require an explicit same-source, same-seed lineage')
    prior=[Path(p).resolve() for p in value['original_cases']]
    if len(set(prior))!=len(prior) or any(p==case or p.parent!=case.parent for p in prior):
        raise ValueError('Prior computations must be distinct attempts of this same case and seed')
    receipts={}
    for p in prior:
        path=p/'provenance/COST.json'
        matches=[h for name,h in value['prior_cost_receipts'].items()
            if str(path)==name or (not Path(name).is_absolute() and str(path).endswith('/'+name))]
        if len(matches)!=1:raise ValueError('Every prior computation needs one sealed cost receipt')
        receipts[str(path)]=matches[0]
    if len(receipts)!=len(value['prior_cost_receipts']):raise ValueError('Unassigned prior cost receipts')
    current=case/'provenance/COST.json';receipts[str(current)]=digest(current)
    output=case/'provenance/RECOMPUTE_COST.json'
    result=aggregate_attempts(receipts,output)
    result['input_sha256'][str(lineage)]=digest(lineage)
    dump(output,result)
    return output


def record(root, *, wall_s, scope='task', output=None, retained_sessions=()):
    root=Path(root).resolve(); hashes={}; requests={}; legacy=[]; unfinished=[]
    def read(path):
        hashes[str(path)]=digest(path)
        return json.loads(path.read_text())
    sessions={};inherited_calls={};extra_models=set();pending=list(root.rglob('SESSION.json'))
    if retained_sessions:
        from .session_continuation import round_folder
        for retained in retained_sessions:
            ref=retained['session']
            path=Path(ref['path']).resolve()
            if digest(path)!=ref['sha256']:
                raise ValueError('Retained cost session evidence changed')
            value=read(path)
            if value.get('continuation_of'):
                raise ValueError('Supply the sealed continuation cost lineage through its actual session')
            session_dir=Path(retained['rounds_directory']).resolve()
            if path in sessions or any(type(row['round']) is not int or row['round']<0 for row in value['rounds']):
                raise ValueError('Retained cost session identity or rounds are invalid')
            sessions[path]=value
            for row in value['rounds']:
                model=round_folder(session_dir,row['round'])/'model'
                if not (model/'call.json').is_file():
                    raise ValueError('Retained completed cost round lacks a call receipt')
                extra_models.add(model)
    while pending:
        path=Path(pending.pop()).resolve()
        if path in sessions:continue
        value=read(path);sessions[path]=value
        prior=value.get('continuation_of')
        if prior is None:continue
        receipt=read(path.parent/'CONTINUATION.json');prior=Path(prior).resolve()
        if Path(receipt['prior_session']).resolve()!=prior:
            raise ValueError('Inherited model-cost lineage disagrees with its session')
        for name,signature in receipt['input_sha256'].items():
            if digest(name)!=signature:raise ValueError('Inherited session cost evidence changed')
            hashes[name]=signature
        inherited_calls[path]=receipt['prior_model_calls']
        pending.append(prior/'SESSION.json')
        extra_models.update(prior.glob('round_*/model'))
    # Only generated request receipts; no recursive scan of response bodies,
    # broker inputs, private credentials or original dataset/model files.
    request_paths=set(root.glob('**/requests/*.json'))|{p for m in extra_models for p in m.glob('requests/*.json')}
    for path in sorted(request_paths):
        value=read(path); uid=value.get('request_uid')
        if not isinstance(uid,str) or not uid:
            raise ValueError('Request cost evidence needs its actual identity')
        if uid in requests and requests[uid]!=value:
            raise ValueError('Same physical model request has conflicting receipts')
        requests[uid]=value
    for path in sorted(set(root.rglob('call.json'))|{m/'call.json' for m in extra_models if (m/'call.json').is_file()}):
        value=read(path);uid=value.get('request_uid')
        if uid:
            if uid not in requests or requests[uid]!=value:
                raise ValueError('Latest model call is not backed by its separate request receipt')
        else:legacy.append(str(path.relative_to(root)) if path.is_relative_to(root) else str(path))
    declared=0
    for path,value in sessions.items():
        count=value.get('model_calls')
        if type(count) is int and count>=0:
            carried=inherited_calls.get(path,0)
            if path in inherited_calls and carried!=sessions[Path(value['continuation_of']).resolve()/'SESSION.json']['model_calls']:
                raise ValueError('Inherited request count differs from the original session evidence')
            if type(carried) is not int or not 0<=carried<=count:
                raise ValueError('Inherited model-call counters cannot be reset or exceed the current total')
            declared+=count-carried
    preparations=[]
    preparation_paths=set(root.glob('**/request_preparation/*.json'))|{p for m in extra_models for p in m.glob('request_preparation/*.json')}
    for path in sorted(preparation_paths):
        value=read(path)
        if value.get('schema')!='dex-request-preparation-v1':
            raise ValueError('Unknown request preparation receipt')
        preparations.append(dict(artifact=str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
            preparation_uid=value['preparation_uid'],status=value['status'],
            network_dispatch=value.get('network_dispatch'),
            provider_invocation_started=value.get('provider_invocation_started'),
            subsequent_identified_requests=[uid for uid,request in requests.items()
                if request.get('preparation_uid')==value['preparation_uid']]))
    usage_keys=('input_tokens','output_tokens','total_tokens')
    stages={};requests_by_stage={};known_tokens={k:0 for k in usage_keys};latency=0.;known_latency=0
    usage_complete=True
    for uid,value in requests.items():
        stage=value.get('stage','unspecified');row=stages.setdefault(stage,dict(requests=0,failed_requests=0))
        requests_by_stage.setdefault(stage, []).append(value)
        row['requests']+=1;row['failed_requests']+=value.get('status')!='complete'
        if value.get('status')=='inflight':unfinished.append(uid)
        usage=_usage(value)
        if all(type(usage.get(k)) is int and usage[k]>=0 for k in usage_keys):
            for key in usage_keys:known_tokens[key]+=usage[key]
        else:usage_complete=False
        if _number(value.get('latency_s')):
            latency+=value['latency_s'];known_latency+=1
    for stage, row in stages.items():
        stage_calls = requests_by_stage[stage]
        row['completed_cache_usage'] = cache_accounting(value for value in stage_calls if value.get('status') == 'complete')
        row['failed_or_pending_cache_usage'] = cache_accounting(
            value for value in stage_calls if value.get('status') != 'complete')
    requests_complete=not legacy and not unfinished and declared<=len(requests)
    tokens_complete=requests_complete and usage_complete
    executions=[]
    for path in sorted(root.rglob('EXECUTION.json')):
        value=read(path)
        executions.append(dict(artifact=str(path.relative_to(root)),failure=value.get('failure'),
            full_source_coverage=value.get('full_source_coverage'),
            speculative_microsteps=value.get('speculative_microsteps'),
            executed_microsteps=value.get('executed_microsteps',value.get('microsteps')),
            provider_wall_s=value.get('wall_time_s',value.get('wall_s'))))
    def total(key):
        values=[r[key] for r in executions]
        return sum(values) if all(_number(v) for v in values) else None
    summary=dict(wall_s=wall_s if _number(wall_s) else None,
        model_requests=len(requests) if requests_complete else None,
        identified_model_requests=len(requests),session_declared_model_calls=declared,
        unidentified_model_call_gap=max(0,declared-len(requests)),
        unidentified_model_call_cost='unknown' if declared>len(requests) else None,
        request_preflight_attempts=len(preparations),
        failed_request_preflights=sum(row['status'] in
            ('preflight_failed','reservation_failed','dispatch_receipt_failed') for row in preparations),
        failed_identified_model_requests=sum(r['failed_requests'] for r in stages.values()),
        request_accounting_complete=requests_complete,token_accounting_complete=tokens_complete,
        model_tokens=known_tokens if tokens_complete else None,
        known_token_subtotal=known_tokens,
        cache_usage=cache_accounting(requests.values()),
        model_latency_s=latency if requests_complete and known_latency==len(requests) else None,
        legacy_call_records=len(legacy),unfinished_request_receipts=len(unfinished),
        by_stage=stages,execution_reports=len(executions),
        speculative_microsteps=total('speculative_microsteps'),
        executed_microsteps=total('executed_microsteps'),
        prior_cached_preparation_cost_included=False)
    attribution=root/'provenance/LIBRARY_ATTRIBUTION.json'
    if attribution.is_file():
        binding=read(attribution);source=Path(binding['source'])
        if digest(source)!=binding['source_sha256']:raise ValueError('Stage-library attribution changed')
        if json.loads(source.read_text())!=binding['value']:raise ValueError('Copied stage-library attribution differs from its bound source')
        hashes[str(source)]=digest(source)
        for name,signature in binding['value']['input_sha256'].items():
            if digest(name)!=signature:raise ValueError('Attributed stage-library evidence changed')
            hashes[name]=signature
        summary['stage_library_attribution']=dict(path=str(attribution),sha256=digest(attribution),
            separate_stage_bindings=True,full_bundle_equivalence_claimed=False)
    reused=root/'provenance/PUBLISHED_REFERENCE.json'
    if reused.is_file():
        lineage=read(reused);parent_summary=None
        for key in ('delivery','provider_plan','source_plan','handoff','scene_review'):
            path=Path(lineage[key])
            if digest(path)!=lineage[key+'_sha256']:
                raise ValueError('Reused RUA1 publication evidence changed: '+key)
            hashes[str(path)]=digest(path)
        prior_cost=lineage.get('prior_reference_cost_record')
        if prior_cost:
            path=Path(prior_cost)
            if digest(path)!=lineage['prior_reference_cost_sha256']:
                raise ValueError('Reused RUA1 cost receipt changed')
            receipt=read(path);parent_summary=receipt['summary']
            for name,signature in receipt['input_sha256'].items():
                if digest(name)!=signature:raise ValueError('Reused RUA1 underlying cost evidence changed')
                hashes[name]=signature
        summary['reused_reference']=dict(publication=str(reused),
            prior_reference_model_calls=lineage.get('prior_reference_model_calls'),
            prior_cost_record=prior_cost,prior_cost_summary=parent_summary,
            prior_cost_unknown=parent_summary is None,new_reference_model_calls=0,
            included_in_actual_new_request_counters=False,
            attributed_full_chain_token_accounting_complete=bool(tokens_complete and parent_summary is not None
                and parent_summary.get('token_accounting_complete') is True),
            attributed_full_chain_model_tokens=({key:known_tokens[key]+parent_summary['model_tokens'][key]
                for key in usage_keys} if tokens_complete and parent_summary is not None
                and parent_summary.get('token_accounting_complete') is True
                and isinstance(parent_summary.get('model_tokens'),dict) else None),
            attributed_full_chain_model_requests=(summary['model_requests']+parent_summary['model_requests']
                if parent_summary is not None and type(parent_summary.get('model_requests')) is int
                and type(summary['model_requests']) is int else None))
    repair_budgets=[]
    for path in sorted(root.glob('stages/retarget/offline_repair/provenance/BUDGET.json')):
        budget=read(path)
        if budget.get('schema')!='dex-offline-repair-budget-v1':
            raise ValueError('Unknown offline repair accounting schema')
        charged=0;known=0
        for row in budget['work']:
            actual=row['actual_microsteps'];reserved=row['reserved_microsteps']
            if type(reserved) is not int or reserved<=0 or (actual is not None and
                    (type(actual) is not int or not 0<=actual<=reserved)):
                raise ValueError('Invalid offline physical cost counter')
            charged+=reserved if actual is None else actual
            known+=0 if actual is None else actual
        if (charged!=budget['new_charged_microsteps'] or known!=budget['new_known_microsteps'] or
                charged+budget['attributed_baseline_microsteps']>budget['limit_microsteps']):
            raise ValueError('Offline repair accounting is inconsistent')
        repair_budgets.append(dict(artifact=str(path.relative_to(root)),
            attributed_baseline_microsteps=budget['attributed_baseline_microsteps'],
            new_known_microsteps=known,new_charged_microsteps=charged,
            unknown_cost_not_refunded=budget['unknown_cost_not_refunded'],
            limit_microsteps=budget['limit_microsteps'],model_calls=budget['model_calls']))
    if repair_budgets:
        summary['offline_repair_accounting']=repair_budgets
        summary['offline_counter_interpretation']='Use offline_repair_accounting for new versus attributed physical work, including draft and independent replays. Execution-report totals are an archive subtotal, not additional work to add again.'
    value=dict(schema='dex-rua-cost-v1',scope=scope,summary=summary,executions=executions,
        request_preparation_records=preparations,
        legacy_records=legacy,input_sha256=hashes,
        inclusive_wall_time_not_sum_of_nested_components=True,
        counter_scope='Forward provider counters; independent replay/rendering/model/tool work remain inside measured wall time, not extra candidate samples',
        unknown_costs_are_not_zero=True,
        cached_preparation_scope='Previously prepared source/perception work is not repriced as a new execution; its original cost requires its own provenance',
        currency_cost=None,pricing_assumed=False)
    output=Path(output) if output is not None else root/'provenance/COST.json'
    dump(output,value)
    return summary
