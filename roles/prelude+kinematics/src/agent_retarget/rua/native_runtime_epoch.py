"""Upgrade a stopped native owner at a verified pre-dispatch program boundary."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from agent_retarget.common import digest
from agent_retarget.rgbd.visual_evidence import write
from agent_retarget import decision_call

FILES = ('SESSION.json','SESSION_POLICY.json','TOOLS.json','CONTEXT.json',
         'OUTPUT_CONTRACT.json','PACKAGE_SOURCE.json','TRANSPORT_POLICY.json')
CYCLE_FILES = ('CYCLE_STATE.json','RECEIVED.json')


def read(path):
    return json.loads(Path(path).read_bytes())


def provider_tool_mismatch_receipt(round_dir, round_index):
    """Keep the exact complete but incompatible API tool request, not a model program.

    The application has no authority to execute the upstream tool. The
    resumed original role sees its intent and uses its own local catalogue.
    """
    model=round_dir/'model'
    if (round_dir/'program').exists() or any((model/n).exists() for n in
            ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','response_retention.json','RECEIVED_IMAGES.json')):
        return None
    try:
        c=read(model/'call.json');wire=c['transport'];target=c['request_target'];uid=c['request_uid']
        if (c.get('round')!=round_index or c.get('status')!='invalid_response' or c.get('transport_error')!='No final output text'
                or target.get('provider')!='alternate' or target.get('model')!='model-prior'
                or target.get('account_id')!='alternate_profile' or c.get('provider_invocation_committed') is not True
                or c.get('http_request_started') is not True or c.get('network_dispatch')!='response_received'):
            return None
        ev=model/'stream_events.json';events=read(ev)
        if not events or events[-1].get('type')!='response.completed' or digest(ev)!=c.get('stream_events_sha256') or len(events)!=wire['events']:return None
        f=events[-1]['response'];output=f.get('output',[])
        if f.get('status')!='completed' or f.get('model')!=target['model'] or f.get('usage')!=c.get('usage'):return None
        if any(x.get('type') not in ('reasoning','function_call') for x in output):return None
        tools=[x for x in output if x.get('type')=='function_call']
        if len(tools)!=1 or tools[0].get('name')!='list_skills' or tools[0].get('status')!='completed':return None
        args=json.loads(tools[0]['arguments'])
        if set(args)!={'limit'} or type(args['limit']) is not int or not 1<=args['limit']<=100:return None
        if any(e.get('type','').startswith('response.output_text.') for e in events):return None
        reqs=sorted((model/'requests').glob('*.json'))
        if len(reqs)!=1 or read(reqs[0])!=c:return None
        d=model/'dispatch_targets'/f'{uid}.json'
        if read(d)!=target or digest(d)!=c['request_target_sha256']:return None
        for n,k in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
            if digest(model/n)!=c[k]:return None
        if read(model/'error.json').get('error')!=c['transport_error']:return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
                    request_ledgers_sha256={x.name:digest(x) for x in reqs},
                    provider_tool_mismatch=dict(name='list_skills',arguments=args,events_sha256=digest(ev),response_id=f.get('id')))
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None


def terminal_provider_failure_receipt(round_dir, round_index):
    """An exact final provider rejection with neither answer nor execution.

    Never treat partial output, an ambiguous pending request, or a retained
    completed answer as a retryable transport boundary.
    """
    import time
    model=Path(round_dir)/'model'
    if (round_dir/'program').exists() or any((model/n).exists() for n in
        ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json',
         'response_retention.json','RECEIVED_IMAGES.json')):
        return None
    try:
        c=read(model/'call.json');wire=c['transport'];target=c['request_target'];uid=c['request_uid']
        if (c.get('round')!=round_index or c.get('usage') is not None
                or c.get('substantive_answer_received') is True or wire.get('terminal_completed') is not False
                or c.get('provider_invocation_committed') is not True or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='response_received' or not any(model in target.get('accepted_response_models',[]) for model in ('model-prior','model-current'))):
            return None
        reqs=sorted((model/'requests').glob('*.json'))
        if not reqs or read(model/'requests'/f'{uid}.json')!=c:
            return None
        if any(r.get('status') not in ('invalid_response','transport_failed') or r.get('substantive_answer_received') is True or r.get('usage') is not None
               for r in map(read,reqs)):
            return None
        route=model/'dispatch_targets'/f'{uid}.json'
        if read(route)!=target or digest(route)!=c['request_target_sha256']:
            return None
        for n,f in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
            if digest(model/n)!=c[f]:return None
        error=read(model/'error.json')
        if error.get('error')!=c.get('transport_error'):return None
        events=model/'stream_events.json'
        if c['status']=='invalid_response' and c.get('transport_error')=='Responses stream reported response.failed':
            es=read(events)
            if digest(events)!=c.get('stream_events_sha256') or len(es)!=wire['events']:return None
            active=[e for e in es if e.get('type')!='response.metadata']
            if [e.get('type') for e in active] not in (['response.failed'],['response.created','response.in_progress','response.failed']):
                return None
            values=[e.get('response') or {} for e in active]
            if any(v.get('output') or v.get('usage') is not None for v in values):return None
            last=values[-1];code=(last.get('error') or {}).get('code')
            explicit_break=(target.get('provider')=='gateway' and target.get('account_id')=='gateway_profile'
                            and target.get('model') in ('model-prior','model-current')
                            and (last.get('error') or {})=={'code':'upstream_stream_break','message':'Upstream stream ended prematurely; safe to retry'}
                            and error.get('raw_response')=={'incomplete_stream_events':es}
                            and all(v.get('model')==target['model'] and v.get('output')==[] for v in values[:-1])
                            and last.get('model') in (None,target['model']) and last.get('output') in (None,[]))
            if last.get('status')!='failed' or (code not in ('upstream_error','codex_usage_limit_exceeded','server_is_overloaded') and not explicit_break):
                return None
            if len(values)>1 and (not values[0].get('id') or any(v.get('id')!=values[0]['id'] for v in values)):
                return None
            terminal=dict(kind='failed_sse_no_answer',code=code,events_sha256=digest(events))
        elif c['status']=='transport_failed' and c.get('http_status') in (403,422,429):
            if events.exists() or c.get('stream_events_sha256') or wire.get('events')!=0 or wire.get('wire_bytes')!=0:
                return None
            http=c['http_status']
            if c.get('transport_error')!=f'Astra HTTP error {http}':return None
            if http==403:
                body=json.loads(error.get('raw_response') or '{}')
                if target.get('provider')!='alternate' or target.get('account_id')!='alternate_profile' or body!={'error': {'message':'insufficient balance','type':'billing_error'}}:
                    return None
            elif http==422:
                body=json.loads(error.get('raw_response') or '{}');err=body.get('error') or {}
                if target.get('provider')!='nvidia' or err.get('type')!='budget_exceeded' or str(err.get('code'))!='422':return None
            else:
                # Never switch an active throttled request or defeat its
                # current cooldown. These are old, terminal, expired denials.
                expiry=(c.get('rate_limit') or {}).get('until_unix_s')
                if not isinstance(expiry,(int,float)) or expiry>time.time():return None
            terminal=dict(kind='terminal_http_rejection',http=http)
        else:return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
            request_ledgers_sha256={x.name:digest(x) for x in reqs},terminal_provider_failure=terminal)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None


def verified_partial_final_epoch_receipt(round_dir, round_index):
    """Reuse the existing exact partial-final checker, without executing a fragment."""
    from .retained_commentary import sealed_commentary_receipt
    model=round_dir/'model'
    try:
        c=read(model/'call.json')
        if c.get('round')!=round_index or c.get('request_target',{}).get('account_id') not in ('alternate_profile','gateway_profile'):
            return None
        proof=sealed_commentary_receipt(model,partial_final=True)
        if not proof:return None
        requests=sorted((model/'requests').glob('*.json'))
        if len(requests)!=1 or read(requests[0])!=c:return None
        proof['evidence_sha256']={str(Path(f).relative_to(model)):v for f,v in proof['evidence_sha256'].items()}
        return dict(call_sha256=digest(model/'call.json'),request_uid=c['request_uid'],
             request_ledgers_sha256={x.name:digest(x) for x in requests},partial_final_interruption=proof)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None


def empty_tls_receipt(round_dir, round_index):
    """A real network failure with no model output or open request; keep the full directory."""
    model=round_dir/'model'
    if (round_dir/'program').exists() or not (model/'call.json').is_file():
        return None
    if any((model/name).exists() for name in
           ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json')):
        return None
    call=read(model/'call.json')
    trace=call.get('transport',{})
    tls='UNEXPECTED_EOF_WHILE_READING' in (call.get('transport_error') or '')
    gateway=False
    if (call.get('http_status')==504 and call.get('transport_error')=='Astra HTTP error 504'
            and (model/'error.json').is_file() and not (model/'stream_events.json').exists()
            and not call.get('stream_events_sha256') and call.get('usage') is None
            and trace.get('terminal_completed') is False):
        error=read(model/'error.json')
        try:body=json.loads(error.get('raw_response') or '')
        except (ValueError,TypeError):body={}
        gateway=(error.get('error')=='Astra HTTP error 504' and isinstance(body,dict)
                 and body.get('error',{}).get('code') in ('codex_connection_pool_timeout','upstream_timeout'))
    # Exact provider receipt for an upload that was not fully received.
    # This is not an inference timeout with possible unretained output.
    body_timeout=False
    if (call.get('http_status')==408 and call.get('transport_error')=='Astra HTTP error 408'
            and (model/'error.json').is_file() and not (model/'stream_events.json').exists()
            and not call.get('stream_events_sha256') and call.get('usage') is None
            and trace.get('terminal_completed') is False):
        error=read(model/'error.json')
        try:body=json.loads(error.get('raw_response') or '')
        except (ValueError,TypeError):body={}
        body_timeout=(error.get('error')=='Astra HTTP error 408' and body=={'error':{
            'type':'invalid_request_error','code':'request_body_timeout',
            'message':'Request body upload stalled; retry with a complete request body.'}})
    # A billing rejection is evidence of a terminal, unanswered request,
    # not permission to retry. Only a separately authorized manual owner
    # migration after quota restoration may consume this boundary.
    quota_rejection=False
    if (call.get('http_status')==403 and call.get('transport_error')=='Astra HTTP error 403'
            and (model/'error.json').is_file() and not (model/'stream_events.json').exists()
            and not call.get('stream_events_sha256') and call.get('usage') is None
            and trace.get('terminal_completed') is False
            and call.get('request_target',{}).get('account_id')=='gateway_profile'):
        error=read(model/'error.json')
        try:body=json.loads(error.get('raw_response') or '')
        except (ValueError,TypeError):body={}
        quota_rejection=(error.get('error')=='Astra HTTP error 403' and isinstance(body,dict)
                         and body.get('error',{}).get('code')=='insufficient_user_quota')
    if (call.get('status')!='transport_failed' or call.get('round')!=round_index
            or not (tls or gateway or body_timeout or quota_rejection)
            or call.get('usage') or trace.get('events')!=0 or trace.get('wire_bytes')!=0):
        return (terminal_provider_failure_receipt(round_dir,round_index) or provider_tool_mismatch_receipt(round_dir,round_index) or verified_partial_final_epoch_receipt(round_dir,round_index))
    requests=sorted((model/'requests').glob('*.json'))
    if not requests:return None
    # An older error and a new in-flight retry can coexist. Do not move it.
    rows=[read(path) for path in requests]
    if any(row.get('status') in (None,'inflight','complete') for row in rows):
        return None
    if not any(row.get('request_uid')==call.get('request_uid') and row.get('status')=='transport_failed' for row in rows):
        return None
    return dict(call_sha256=digest(model/'call.json'),request_uid=call['request_uid'],
        request_ledgers_sha256={path.name:digest(path) for path in requests})


def retained_responses_prefix(root, stage):
    """Read the exact original stage prompt, or the last active runtime epoch.
    No history is replayed. Check both the provider receipt and frozen input.
    """
    import hashlib
    root = Path(root)
    policy = read(root/'SESSION_POLICY.json')
    marker = root/'RUNTIME_EPOCH.json'
    first = read(marker)['first_round'] if marker.is_file() else 0
    folder = root/f'round_{first:03d}'/'model'
    text = (folder/'prompt.txt').read_text()
    call = read(folder/'call.json')
    prefix, sep, _ = text.partition('\nCURRENT ROUND INPUT:\n')
    sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
    if (not sep or sha(text)!=call['prompt_sha256']
            or sha(prefix)!=policy.get('developer_prefix_sha256')):
        raise ValueError('Retained Responses epoch prefix does not match its request receipt')
    raw = prefix.split('\nFROZEN PUBLIC STAGE INPUT:\n',1)[1]
    frozen, _ = json.JSONDecoder().raw_decode(raw)
    if (frozen['stage']!=stage or frozen['context']!=read(root/'CONTEXT.json')
            or frozen['tools']!=read(root/'TOOLS.json')
            or frozen['program_output_contract']!=read(root/'OUTPUT_CONTRACT.json')):
        raise ValueError('Retained Responses stage prefix differs from its original public inputs')
    return prefix, frozen['context']


def read_boundary(ref, root):
    path = Path(ref['path']).resolve(strict=True)
    if digest(path) != ref['sha256'] or not path.is_relative_to(root.parents[2]):
        raise ValueError('Use the host-authored boundary for this case workspace.')
    boundary = read(path)
    if (boundary['schema'] != 'dex-native-runtime-epoch-v1' or boundary['session'] != str(root)
            or set(boundary['session_files']) != set(FILES)
            or set(boundary['cycle_files']) != set(CYCLE_FILES)):
        raise ValueError('Runtime epoch has a different scope or missing receipts.')
    for folder, records in ((root,boundary['session_files']), (root.parent,boundary['cycle_files'])):
        if any(digest(folder/name)!=sha for name,sha in records.items()):
            raise ValueError('Original owner, tools, or received evidence changed at the migration boundary.')
    if digest(root.parents[1]/'NATIVE_DYNAMICS_INPUT.json') != boundary['native_input_sha256']:
        raise ValueError('Original native scientific inputs changed.')
    upcoming = root/f"round_{boundary['round']:03d}"
    # A prepared but undispatched directory may still be present during the
    # read-only check. The controller archives it before launching this epoch.
    if (empty := boundary.get('empty_tls')) is not None:
        archive = path.parent/'before'/'empty_tls_round'
        origin = upcoming if upcoming.is_dir() else archive
        if empty_tls_receipt(origin,boundary['round']) != empty:
            raise ValueError('The retained TLS failure changed or a new request is in flight.')
        if boundary.get('previous_account') and boundary['previous_account']!=boundary['account']:
            last=read(origin/'model/call.json')
            if last.get('request_target',{}).get('account_id')!=boundary['previous_account']:
                raise ValueError('Original failed account differs from the bound provider migration')
    elif (upcoming/'program').exists() or (upcoming/'model/call.json').exists() or any(
            (upcoming/'model/requests').glob('*.json')):
        raise ValueError('The original owner already entered the next request or program.')
    return boundary


def verify_checkpoint(root, boundary, route, context, policy, output_schema):
    status = read(root/'SESSION.json')
    round_index = boundary['round']
    eligible_status = ('running','infrastructure_or_transport_error') if boundary.get('empty_tls') else ('running',)
    if (status['status'] not in eligible_status or status['stage'] != 'reference.native_operation'
            or not round_index or len(status['rounds']) != round_index
            or status['model_calls'] != boundary['model_calls']):
        raise ValueError('Runtime epoch must start after the last committed original program.')
    prior = read(root/'SESSION_POLICY.json')
    mutable = {'developer_prefix_sha256','package_source_sha256'}
    # A new epoch may opt into the compact append-only history protocol.
    # No scientific parameters, account, tool authority or budgets change.
    mutable.update(k for k in ('compact_native_history','append_visual_history','compact_repeated_current_context')
                   if policy.get(k) is True and prior.get(k) in (None,False,True))
    if any(prior.get(k)!=policy[k] for k in policy if k not in mutable):
        raise ValueError('The owner stage policy changed outside the runtime epoch.')
    if read(root/'OUTPUT_CONTRACT.json') != output_schema or route['account_id'] != boundary['account']:
        raise ValueError('Use the original output contract and approved account.')
    original_context = read(root/'CONTEXT.json')
    evolving = {'agent_governance','library_guidance','operation_topics','task_experience'}
    if ({k:v for k,v in context.items() if k not in evolving}
            != {k:v for k,v in original_context.items() if k not in evolving}):
        raise ValueError('The upgraded owner scientific context differs from its original context.')
    from .session_continuation import round_folders
    def verify_round(item):
        number, folder = item
        proposal = decision_call.audit_provenance(folder/'model',read(folder/'model/call.json'))
        if (proposal['program'] != status['rounds'][number]['program']
                or read(folder/'program/RESULT.json') != status['rounds'][number]['execution']):
            raise ValueError(f'Original program {number} is missing or differs from the stage history.')

    with ThreadPoolExecutor(max_workers=6) as workers:
        for _ in workers.map(verify_round, enumerate(round_folders(root, range(round_index)))):
            pass
    cycle = read(root.parent/'CYCLE_STATE.json')
    if cycle['selected']:
        raise ValueError('The original owner already signed the result.')
    return status


def record_epoch(root, boundary, context, tools, policy, sha, *, accepted_images, verify_only):
    proposed = [tool.public() for tool in tools]
    command = next(tool for tool in proposed if tool['name']=='run_case_command')
    argv = command['arguments']['properties']['argv']['items']
    prior_package = read(root/'SESSION_POLICY.json')['package_source_sha256']
    value = dict(status='verified_before_dispatch' if verify_only else 'applied',
                 previous_package_source_sha256=prior_package,
                 first_round=boundary['round'], previous_model_calls=boundary['model_calls'],
                 original_session_sha256=boundary['session_files']['SESSION.json'],
                 original_policy_sha256=boundary['session_files']['SESSION_POLICY.json'],
                 original_tool_table_sha256=boundary['session_files']['TOOLS.json'],
                 native_input_sha256=boundary['native_input_sha256'],
                 cycle_state_sha256=boundary['cycle_files']['CYCLE_STATE.json'],
                 received_images=accepted_images, package_source_sha256=sha,
                 developer_prefix_sha256=policy['developer_prefix_sha256'],
                 command_argument_limits=argv, completed_programs_replayed=False)
    if boundary.get('previous_account'):
        value.update(previous_account=boundary['previous_account'],account=boundary['account'])
    if verify_only:
        return value
    if (root/f"round_{boundary['round']:03d}").exists() or (root/'RUNTIME_EPOCH.json').exists():
        raise ValueError('The supervisor must archive undispatched preparation before a unique cutover.')
    write(root/'CONTEXT.json',context)
    write(root/'TOOLS.json',proposed)
    write(root/'SESSION_POLICY.json',policy)
    write(root/'PACKAGE_SOURCE.json',dict(path=str(Path(__file__).resolve().parent.parent),sha256=sha))
    write(root/'RUNTIME_EPOCH.json',value)
    return value
