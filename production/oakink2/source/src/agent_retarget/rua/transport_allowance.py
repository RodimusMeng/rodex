"""Versioned, receipt-based RUA role continuation admission.

No new call ledger: every dispatched request is identified by the existing
session requests/ receipts; all input bytes remain bound in its continuation.
"""
from pathlib import Path
import json
from agent_retarget.common import digest

SCHEMA='dex-rua-role-transport-allowance-v1'

def load_historical_evidence(reference):
    """Bind a host-only exact-byte snapshot to an original receipt input."""
    if reference is None:return {}
    if not isinstance(reference,dict) or set(reference)!={'path','sha256'}:raise ValueError('Historical evidence needs one immutable host receipt')
    receipt_path=Path(reference['path']).resolve()
    if digest(receipt_path)!=reference['sha256']:raise ValueError('Historical evidence receipt changed')
    record=json.loads(receipt_path.read_text())
    if record.get('schema')!='dex-direct-workbench-forensic-recovery-v1' or record.get('old_or_current_state_modified') is not False or record.get('agent_answers_replayed') is not False:
        raise ValueError('Invalid historical evidence recovery receipt')
    original=Path(record['original_state_path']).resolve();snapshot=Path(record['reconstructed_original_snapshot']).resolve();continuation=Path(record['continuation_receipt']).resolve()
    expected=record['original_bound_sha256']
    if (digest(original)!=record['current_state_sha256'] or digest(snapshot)!=expected or record.get('reconstructed_original_sha256')!=expected
            or digest(continuation)!=record['continuation_receipt_sha256'] or json.loads(continuation.read_text()).get('input_sha256',{}).get(str(original))!=expected):
        raise ValueError('Original snapshot, current state or original receipt binding changed')
    return {str(original):dict(sha256=expected,snapshot=str(snapshot),receipt=str(receipt_path),receipt_sha256=digest(receipt_path),continuation=str(continuation))}

def bound_evidence_matches(name, expected, historical=None):
    path=str(Path(name).resolve())
    if digest(path)==expected:return True
    row=(historical or {}).get(path)
    return bool(row and row['sha256']==expected and digest(row['snapshot'])==expected)

def no_substantive_output(call, error):
    """Accept only transport interruption with no visible/generated output.

    Missing raw response is allowed only for transport_failed. Metadata-only
    Responses streams require exact streaming-interruption status and event
    types; any reasoning, output item, content, delta, tool or provider error
    prevents automatic retry.
    """
    if not isinstance(call,dict) or not isinstance(error,dict) or 'raw_response' not in error:
        return False
    from agent_retarget.astra_client import managed_throttle
    if managed_throttle(call):return True
    raw=error['raw_response']
    if raw is None:
        # HTTP/provider errors are not an empty transport even when their
        # response body is unavailable. Preserve them for explicit handling.
        message=str(call.get('transport_error') or error.get('error') or '')
        return (call.get('status')=='transport_failed'
                and call.get('http_status') is None
                and not message.lower().startswith(('astra http error', 'http error', 'http status')))
    if (call.get('status')!='invalid_response' or not isinstance(raw,dict)
            or error.get('error')!='Responses stream ended without response.completed'
            or set(raw)!={'incomplete_stream_events'}):
        return False
    events=raw['incomplete_stream_events']
    if not isinstance(events,list) or not events:return False
    for event in events:
        if not isinstance(event,dict) or event.get('type') not in ('response.created','response.in_progress','response.queued'):
            return False
        response=event.get('response')
        if not isinstance(response,dict) or response.get('output') not in (None,[]) or response.get('error') is not None:
            return False
        if any(k in event for k in ('delta','item','part','text','arguments')):return False
    return True


def billing_rejection(call, error):
    """Recognize only the retained, answer-free 403 insufficient-balance receipt."""
    if not isinstance(call,dict) or not isinstance(error,dict):return False
    if (call.get('status')!='transport_failed' or call.get('transport_error')!='Astra HTTP error 403'
            or call.get('http_status') not in (None,403) or error.get('error')!='Astra HTTP error 403'
            or call.get('provider_invocation_started') is not True
            or call.get('provider_invocation_committed') is not True
            or call.get('stream_events_sha256') is not None
            or call.get('network_dispatch')!='response_received' or not call.get('request_uid')):return False
    try:body=json.loads(error['raw_response'])
    except (KeyError,TypeError,json.JSONDecodeError):return False
    return body=={'error':{'type':'billing_error','message':'insufficient balance'}}


def partial_response_fragment(call, error):
    """Describe a truncated *substantive* stream; never classify it as empty.

    Only original text deltas are exposed, unchanged. Encrypted reasoning is
    identified as opaque and is never claimed to have been recovered. Tool
    outputs, provider failures, complete responses and unknown event types are
    ineligible. The caller binds the entire untouched error receipt separately.
    """
    from .retained_commentary import sealed_commentary_fragment
    sealed = sealed_commentary_fragment(call, error)
    if sealed is not None:
        return sealed
    if call.get('status')!='invalid_response' or error.get('error')!='Responses stream ended without response.completed':return None
    raw=error.get('raw_response')
    if not isinstance(raw,dict) or set(raw)!={'incomplete_stream_events'}:return None
    events=raw['incomplete_stream_events']
    if not isinstance(events,list) or not events:return None
    metadata={'response.created','response.in_progress','response.queued'}
    item_events={'response.output_item.added','response.output_item.done'}
    text_events={'response.content_part.added','response.content_part.done','response.output_text.delta','response.output_text.done'}
    output=[];summary=[];opaque=False
    for event in events:
        if not isinstance(event,dict):return None
        kind=event.get('type')
        if kind in metadata:
            response=event.get('response')
            if not isinstance(response,dict) or response.get('error') is not None or response.get('output') not in (None,[]):return None
        elif kind in item_events:
            item=event.get('item')
            if not isinstance(item,dict) or item.get('type') not in ('message','reasoning'):return None
            if item.get('type')=='reasoning':
                if item.get('summary') not in (None,[]) or item.get('content') not in (None,[]):return None
                if item.get('encrypted_content'):opaque=True
            if item.get('type')=='message' and (item.get('role')!='assistant' or item.get('content') not in (None,[])):return None
        elif kind in ('response.reasoning_summary_part.added','response.reasoning_summary_part.done'):
            part=event.get('part')
            if not isinstance(part,dict) or part.get('type')!='summary_text' or part.get('text') not in (None,''):return None
        elif kind=='response.reasoning_summary_text.delta':
            value=event.get('delta')
            if not isinstance(value,str):return None
            summary.append(value)
        elif kind=='response.reasoning_summary_text.done':
            value=event.get('text')
            if not isinstance(value,str) or value!=''.join(summary):return None
        elif kind in text_events:
            if kind=='response.output_text.delta':
                value=event.get('delta')
                if not isinstance(value,str):return None
                output.append(value)
            elif kind.startswith('response.content_part'):
                part=event.get('part')
                if not isinstance(part,dict) or part.get('type')!='output_text' or part.get('text') not in (None,''):return None
        else:return None
    text=''.join(output)
    if not text and not summary and not opaque:return None
    return dict(incomplete_output_text=text,visible_reasoning_summary=''.join(summary),opaque_reasoning_present=opaque,
        completed_response=False,original_request_replayed=False,
        scope='Original truncated stream evidence; no complete program was accepted. Opaque reasoning cannot be restored or represented as its contents.')


def derive_lineage_edge(session, new_package):
    """Verify a missing receipt's parent edge from the original sent host authorization."""
    from .session import implementation_identity,implementation_files
    root=Path(session).resolve();state_path=root/'SESSION.json';policy_path=root/'SESSION_POLICY.json'
    state=json.loads(state_path.read_text());policy=json.loads(policy_path.read_text());parent=Path(state['continuation_of']).resolve()
    if not state.get('stage') or policy.get('stage')!=state['stage']:raise ValueError('Leaf stage policy differs')
    parent_state=parent/'SESSION.json';parent_policy=parent/'SESSION_POLICY.json'
    old_state=json.loads(parent_state.read_text());old_policy=json.loads(parent_policy.read_text())
    if old_state.get('stage')!=state['stage'] or old_policy.get('stage')!=state['stage']:raise ValueError('Parent stage differs')
    if old_state.get('status')!='infrastructure_or_transport_error' or any(r.get('accepted_by_host') for r in old_state.get('rounds',[])):
        raise ValueError('Parent is not an unaccepted failed session')
    if any(old_policy.get(k)!=v for k,v in policy.items() if k!='package_source_sha256'):
        raise ValueError('Original stage policy or limits changed')
    evidence={str(p):digest(p) for p in (state_path,policy_path,parent_state,parent_policy)};refs=[]
    models=sorted(root.glob('round_*/model'))
    if not models:raise ValueError('No original requests bind the missing edge')
    for model in models:
        inp=model/'input.json';call=model/'call.json';ledger=json.loads(call.read_text());value=json.loads(inp.read_text())
        if digest(inp)!=ledger.get('input_sha256') or value.get('stage')!=state['stage']:
            raise ValueError('Original continuation request changed or stage differs')
        uid=ledger.get('request_uid');request=model/'requests'/f'{uid}.json'
        if not uid or not ledger.get('provider_invocation_committed') or json.loads(request.read_text())!=ledger:
            raise ValueError('Continuation request identity not bound to committed ledger')
        ref=value.get('context',{}).get('execution_continuation')
        if not isinstance(ref,dict) or ref.get('kind')!='host_engineering_continuation' or not ref.get('evidence') or not ref.get('evidence_sha256'):
            raise ValueError('Original request lacks engineering authorization binding')
        refs.append((str(Path(ref['evidence']).resolve()),ref['evidence_sha256']))
        evidence.update({str(inp):digest(inp),str(call):digest(call),str(request):digest(request)})
    if any(r!=refs[0] for r in refs):raise ValueError('Original continuation requests bind different authorizations')
    auth_path=Path(refs[0][0]);auth=json.loads(auth_path.read_text())
    if digest(auth_path)!=refs[0][1] or auth.get('kind')!='host_engineering_continuation' or Path(auth['prior_session']).resolve()!=parent or auth.get('prior_session_sha256')!=digest(parent_state):
        raise ValueError('Original authorization does not bind the parent')
    role_policy=auth.get('role_transport_policy',{})
    if (role_policy.get('schema')!=SCHEMA or role_policy.get('extra_limit')!=2
            or role_policy.get('logical_limit')!=old_policy.get('max_rounds')):
        raise ValueError('Original role allocation differs from stage policy')
    old_package=Path(auth['original_package']).resolve();new_package=Path(new_package).resolve()
    if (implementation_identity(old_package)!=old_policy.get('package_source_sha256')
            or implementation_identity(new_package)!=policy.get('package_source_sha256')
            or auth.get('new_package_source_sha256')!=policy.get('package_source_sha256')):
        raise ValueError('Original package identities differ from authorization')
    before=implementation_files(old_package);after=implementation_files(new_package)
    changed={p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)}
    if changed!=set(auth['allowed_changed_files']):
        raise ValueError('Original authorized implementation changes differ')
    if changed & {'retarget/optimize.py','retarget/execution.py','retarget/contracts.py','evaluation.py','contact_observation.py'}:
        raise ValueError('Original authorization changed a protected scientific provider')
    if set(auth.get('context_changed_keys',[])) & {'prompt','source_id','source_kind','original_reference','task','mutable_objects','read_only','output_contract','scope','model_allocation','maximum_total_model_calls','geometry_contract','reference_authority','protocol','physics','initial_state','score','seed'}:
        raise ValueError('Original authorization changed protected context')
    evidence[str(auth_path)]=digest(auth_path)
    science=auth.get('scientific_input_sha256')
    if not isinstance(science,dict) or not science:raise ValueError('Original scientific input bindings missing')
    restoration=auth['state_restoration'];rest_path=Path(restoration['path']).resolve()
    if digest(rest_path)!=restoration['sha256']:raise ValueError('Original restoration receipt changed')
    restored=json.loads(rest_path.read_text())
    if restored.get('completed_tools_replayed') is not False or restored.get('original_answers_redrawn') is not False:
        raise ValueError('Original restoration does not preserve prior effects')
    restored_inputs=restored.get('input_sha256')
    if not isinstance(restored_inputs,dict) or restored_inputs.get(str(parent_state))!=digest(parent_state):
        raise ValueError('Original restoration does not bind parent state')
    for name,sha in {**science,**restored_inputs}.items():
        if digest(name)!=sha:raise ValueError('Original scientific or restoration input changed')
        evidence[name]=sha
    evidence[str(rest_path)]=digest(rest_path)
    return dict(schema='dex-derived-session-lineage-edge-v1',session=str(root),prior_session=str(parent),
        original_authorization=str(auth_path),original_authorization_sha256=digest(auth_path),new_package=str(new_package),
        input_sha256=evidence,exact_original_receipt_recovered=False,
        scope='Parent edge independently derived from original request-bound host authorization and verified state; original CONTINUATION receipt unavailable')


def audit_lineage(session, logical_limit, *, role, extra_limit=2, prior_direct_ledger=None, derived_lineage=None, completion_policy=None,historical_evidence=None):
    """Verify every prior actual request; preserve the existing session lineage."""
    historical=load_historical_evidence(historical_evidence)
    role_stages={'initial_review':'reference.scene_review','builder':'reference.scene_completion',
                 'revised_review':'reference.scene_review','source_execution_fidelity':'reference.source_review',
                 'direct_source_builder':'reference.observation'}
    if role not in role_stages or type(logical_limit) is not int:raise ValueError('Unsupported role allocation')
    expected_stage=role_stages[role]
    if type(extra_limit) is not int or not 0<=extra_limit<=2:raise ValueError('Transport allowance must be 0..2')
    unlimited=completion_policy is not None;policy_inputs={}
    if unlimited:
        from .completion_policy import load_completion_policy
        root=Path(session).resolve();request_files=sorted(root.glob('round_*/model/input.json'))
        if not request_files:raise ValueError('Completion policy needs an original source-bound request')
        input_path=request_files[0];call_path=input_path.parent/'call.json';call=json.loads(call_path.read_text())
        if digest(input_path)!=call.get('input_sha256'):raise ValueError('Original source request changed')
        context=json.loads(input_path.read_text()).get('context',{});inventory=context.get('bound_source_geometry_inventory') or {}
        source_id=context.get('source_id') or context.get('original_source_id') or inventory.get('source_id')
        if not isinstance(source_id,str) or not source_id:raise ValueError('Original request lacks source identity')
        policy=load_completion_policy(completion_policy,expected_source_id=source_id)
        policy_path=Path(completion_policy['path']).resolve();plan_path=Path(policy['original_plan']).resolve()
        policy_inputs={str(policy_path):digest(policy_path),str(plan_path):digest(plan_path),str(input_path):digest(input_path),str(call_path):digest(call_path)}
    direct_programs=direct_overhead=direct_actual=direct_batch_base=0;direct_input={}
    if prior_direct_ledger is not None:
        if role!='builder' or not isinstance(prior_direct_ledger,dict) or set(prior_direct_ledger)!={'path','sha256'}:raise ValueError('Invalid bound direct source ledger')
        path=Path(prior_direct_ledger['path']).resolve()
        if digest(path)!=prior_direct_ledger['sha256']:raise ValueError('Direct source ledger changed')
        record=json.loads(path.read_text())
        from .direct_observation import verify_direct_observation
        direct=verify_direct_observation(path,record['plan'])
        direct_programs=direct['prior_builder_program_rounds'];direct_overhead=direct['prior_builder_overhead'];direct_actual=direct['prior_builder_calls']
        direct_batch_base=direct.get('prior_builder_batch_base',0)
        if type(direct_batch_base) is not int or not 0<=direct_batch_base<=direct_programs or direct_batch_base%8 or (direct_batch_base and not unlimited):raise ValueError('Invalid retained direct batch boundary')
        if direct_actual!=direct_programs+direct_overhead or (not unlimited and direct_overhead>extra_limit):raise ValueError('Direct source expenditure is inconsistent')
        direct_input[str(path)]=digest(path)
    expected_limit=(8-(direct_programs-direct_batch_base) if role=='builder' else 8 if role=='direct_source_builder' else 4)
    if logical_limit!=expected_limit or logical_limit<1:raise ValueError('Unsupported role allocation')
    session_extra=max(0,extra_limit-direct_overhead)
    root=Path(session).resolve();seen_sessions=set();requests={};inputs={**direct_input,**policy_inputs};current=root
    while current:
        if current in seen_sessions:raise ValueError('Cyclic session lineage')
        seen_sessions.add(current);state_path=current/'SESSION.json';state=json.loads(state_path.read_text());inputs[str(state_path)]=digest(state_path)
        if state.get('stage')!=expected_stage:raise ValueError('Role does not match every session in original lineage')
        if unlimited:
            batch_policy=current/'SESSION_POLICY.json';stage_policy=json.loads(batch_policy.read_text());inputs[str(batch_policy)]=digest(batch_policy)
            first_limit=stage_policy.get('max_rounds');rows=state.get('completion_batches',[])
            if type(first_limit) is not int or first_limit<1 or not isinstance(rows,list):raise ValueError('Completion lineage lacks bounded batch metadata')
            following_limit=8 if role in ('builder','direct_source_builder') else 4
            boundary=first_limit
            for row in rows:
                if not isinstance(row,dict) or row!={'start_round':boundary,'maximum_rounds':following_limit}:
                    raise ValueError('Completion lineage has an invalid role batch boundary')
                boundary+=following_limit
            if len(state.get('rounds',[]))>boundary:
                raise ValueError('Completion lineage exceeds its explicitly recorded batch bounds')
            ancestor_inputs=sorted(current.glob('round_*/model/input.json'))
            if not ancestor_inputs:raise ValueError('Completion lineage lacks a source-bound ancestor request')
            inp=ancestor_inputs[0];ledger_path=inp.parent/'call.json';entry=json.loads(ledger_path.read_text());ctx=json.loads(inp.read_text()).get('context',{});inv=ctx.get('bound_source_geometry_inventory') or {}
            if digest(inp)!=entry.get('input_sha256') or (ctx.get('source_id') or ctx.get('original_source_id') or inv.get('source_id'))!=policy['source_id']:
                raise ValueError('Completion lineage source differs from host authorization')
            inputs[str(inp)]=digest(inp);inputs[str(ledger_path)]=digest(ledger_path)
        for rec in sorted(current.glob('round_*/model/requests/*.json')):
            ledger=json.loads(rec.read_text());uid=ledger.get('request_uid')
            if not uid or not ledger.get('provider_invocation_committed'):continue
            if uid in requests:
                if requests[uid]['ledger']!=ledger:raise ValueError('Conflicting actual request identity')
                continue
            model=rec.parent.parent;call_file=model/'call.json';error_file=model/'error.json'
            call=json.loads(call_file.read_text()) if call_file.is_file() else {}
            error=json.loads(error_file.read_text()) if error_file.is_file() else None
            if call.get('request_uid')!=uid:
                # Earlier auto retries are archived with their exact call/error.
                match=[]
                for p in (model/'transport').glob('failure_[0-9][0-9][0-9].json'):
                    archived=json.loads(p.read_text())
                    if archived.get('original_call',{}).get('request_uid')==uid:match.append((p,archived))
                if len(match)!=1:raise ValueError('Missing uniquely bound request failure')
                p,archived=match[0];inputs[str(p)]=digest(p);call,error=archived['original_call'],archived['error']
                health=archived.get('network_health')
                if health is not None:
                    if not isinstance(health,dict) or set(health)!={'path','sha256'} or digest(health['path'])!=health['sha256']:
                        raise ValueError('Recorded circuit health evidence changed')
                    inputs[health['path']]=health['sha256']
                if call.get('stream_events_sha256'):
                    stream=Path(archived.get('stream_archive') or '')
                    if not stream.is_file() or digest(stream)!=call['stream_events_sha256'] or archived.get('stream_sha256')!=call['stream_events_sha256']:
                        raise ValueError('Archived transport stream evidence changed')
                    inputs[str(stream)]=digest(stream)
            if call!=ledger:raise ValueError('Request ledger differs from retained original call')
            inputs[str(rec)]=digest(rec)
            if call_file.is_file():inputs[str(call_file)]=digest(call_file)
            if error_file.is_file():inputs[str(error_file)]=digest(error_file)
            classification=('complete' if ledger.get('status')=='complete' else
                            'no_substantive_output_transport' if no_substantive_output(call,error) else
                            'partial_response' if partial_response_fragment(call,error or {}) is not None else
                            'billing_rejection' if (call_file.is_file() and json.loads(call_file.read_text())==call
                                and billing_rejection(call,error) and not any((model/n).exists() for n in
                                    ('decision.json','response.json','raw_response.txt','response_retention.json','stream_events.json'))) else 'nonempty_or_unclassified')
            requests[uid]=dict(ledger=ledger,classification=classification)
        continuation=state.get('continuation_of')
        if continuation:
            receipt_path=current/'CONTINUATION.json'
            try:
                receipt=json.loads(receipt_path.read_text());inputs[str(receipt_path)]=digest(receipt_path)
            except OSError:
                if not isinstance(derived_lineage,dict) or set(derived_lineage)!={'path','sha256'}:raise ValueError('Missing original continuation receipt needs explicitly bound derived lineage')
                derived_path=Path(derived_lineage['path']).resolve();receipt=json.loads(derived_path.read_text())
                if digest(derived_path)!=derived_lineage['sha256'] or receipt!=derive_lineage_edge(current,receipt['new_package']):raise ValueError('Derived lineage evidence changed')
                inputs[str(derived_path)]=digest(derived_path)
            if Path(receipt['prior_session']).resolve()!=Path(continuation).resolve():raise ValueError('Continuation lineage mismatch')
            for name,sha in receipt['input_sha256'].items():
                if not bound_evidence_matches(name,sha,historical):raise ValueError('Inherited evidence changed')
            for recovered in historical.values():
                inputs[recovered['receipt']]=recovered['receipt_sha256'];inputs[recovered['snapshot']]=recovered['sha256']
            current=Path(continuation).resolve()
        else:current=None
    state=json.loads((root/'SESSION.json').read_text())
    if state.get('stage')!=expected_stage:raise ValueError('Role does not match original session stage')
    actual=state['model_calls'];logical=len(state['rounds'])
    if actual!=len(requests):raise ValueError('Actual request ledger incomplete; no inferred free attempts')
    empty=sum(r['classification']=='no_substantive_output_transport' for r in requests.values())
    complete=sum(r['classification']=='complete' for r in requests.values())
    partial=sum(r['classification']=='partial_response' for r in requests.values())
    billing=sum(r['classification']=='billing_rejection' for r in requests.values())
    others=sum(r['classification']=='nonempty_or_unclassified' for r in requests.values())
    if complete!=logical:raise ValueError('Actual complete answers and retained program rounds differ')
    if not unlimited and (logical>logical_limit or empty+partial+billing+others>session_extra or actual>logical_limit+session_extra):raise ValueError('Original role/transport budget exhausted')
    return dict(schema=SCHEMA,role=role,actual_attempts=actual,completed_program_rounds=logical,
        empty_transport_attempts=empty,partial_response_attempts=partial,billing_rejection_attempts=billing,nonempty_or_unclassified_attempts=others,
        remaining_program_rounds=None if unlimited else logical_limit-logical,remaining_extra_transport=max(0,session_extra-empty-partial-billing-others),
        remaining_actual_attempts=None if unlimited else logical_limit+session_extra-actual,
        direct_prior_actual_attempts=direct_actual,direct_prior_program_rounds=direct_programs,direct_prior_transport_overhead=direct_overhead,direct_prior_batch_base=direct_batch_base,
        request_ids=sorted(requests),input_sha256=inputs,original_costs_retained=True,completion_driven=unlimited)
