"""Reopen a complete, schema-valid assistant item from an interrupted Responses stream."""
import hashlib
import json

from agent_retarget.common import digest


# These provider-side envelopes are not Responses events and do not carry
# sequence_number. Permit only the exact observed framing, not arbitrary
# unknown events. The original transcript and hash remain authoritative.
_SIDE_BANDS = {
    'codex.rate_limits': {'type','plan_type','rate_limits','code_review_rate_limits','additional_rate_limits','credits','promo'},
    'codex.response.metadata': {'type','headers'},
    'responsesapi.websocket_timing': {'type','timing_metrics'},
}


def canonical_response_events(events):
    if not isinstance(events,list) or not events or not all(isinstance(e,dict) for e in events):
        raise ValueError('Expected a retained Responses event list')
    indexed=[(i,e) for i,e in enumerate(events) if e.get('type') in _SIDE_BANDS]
    if not indexed:
        return events
    kinds=[e['type'] for _,e in indexed]
    prefix=['codex.rate_limits','codex.response.metadata']
    expected=prefix+(['responsesapi.websocket_timing'] if kinds[-1]=='responsesapi.websocket_timing' else [])
    positions=[0,1]+([len(events)-1] if len(expected)==3 else [])
    if kinds!=expected or [i for i,_ in indexed]!=positions:
        raise ValueError('Unknown order or occurrence of provider-side stream envelopes')
    if any(set(e)!=_SIDE_BANDS[e['type']] for _,e in indexed):
        raise ValueError('Provider-side stream envelope does not match its observed contract')
    if not isinstance(events[1]['headers'],dict):
        raise ValueError('Provider-side headers are not a metadata object')
    if len(expected)==3 and not isinstance(events[-1]['timing_metrics'],dict):
        raise ValueError('Provider-side timing is not a metadata object')
    stream=[e for e in events if e.get('type') not in _SIDE_BANDS]
    if not stream or stream[0].get('type')!='response.created':
        raise ValueError('Provider-side framing does not surround a Responses stream')
    return stream



def _sealed_summary_parts(stream, item_id):
    """Revalidate multiple ordered parts only when reading an existing complete receipt.
    No data here can supply public text, program bytes, a decision or a fresh retry.
    """
    summaries = []
    deltas = None
    finished = False
    sealed = False
    for e in stream:
        kind = e['type']
        if kind == 'response.output_item.done' and e.get('item', {}).get('id') == item_id:
            if (deltas is not None or len(summaries) < 2 or sealed
                    or e['item'].get('summary') != summaries or e['item'].get('type') != 'reasoning'):
                raise ValueError('Archived auxiliary item does not match all of its completed parts')
            sealed = True
        if e.get('item_id') != item_id:
            continue
        index = e.get('summary_index')
        if sealed or type(index) is not int or index != len(summaries):
            raise ValueError('Invalid auxiliary part identity or order')
        if kind == 'response.reasoning_summary_part.added' and deltas is None:
            if e.get('part') != {'type':'summary_text', 'text':''}:
                raise ValueError('Unexpected auxiliary part header')
            deltas = []
            finished = False
        elif kind == 'response.reasoning_summary_text.delta' and deltas is not None and not finished:
            if not isinstance(e.get('delta'), str):
                raise ValueError('Invalid auxiliary part fragment')
            deltas.append(e['delta'])
        elif kind == 'response.reasoning_summary_text.done' and deltas and not finished:
            if e.get('text') != ''.join(deltas):
                raise ValueError('Inconsistent auxiliary part closure')
            finished = True
        elif kind == 'response.reasoning_summary_part.done' and deltas is not None and finished:
            if e.get('part') != {'type':'summary_text', 'text':''.join(deltas)}:
                raise ValueError('Inconsistent auxiliary part record')
            summaries.append(e['part'])
            deltas = None
        else:
            raise ValueError('Unrecognized sequence in archived auxiliary item')
    if not sealed:
        raise ValueError('Unterminated auxiliary item')


def _validate_closed_sideband_items(stream, *, archived=False):
    rechecked = set()
    # A closed text decision cannot hide a provider tool (or a refusal) in
    # another output item. Reasoning is opaque evidence and never executed.
    allowed={'response.created','response.in_progress','response.metadata',
             'response.output_item.added','response.output_item.done',
             'response.content_part.added','response.content_part.done',
             'response.output_text.delta','response.output_text.done',
             'response.reasoning_summary_part.added','response.reasoning_summary_part.done',
             'response.reasoning_summary_text.delta','response.reasoning_summary_text.done'}
    if any(e.get('type') not in allowed for e in stream):
        raise ValueError('Unknown, refusal, or tool event cannot qualify as a retained text decision')
    created=stream[0]['response'];rid=created.get('id')
    if not rid or any((e.get('response') or {}).get('id',rid)!=rid or e.get('response_id',rid)!=rid
                      for e in stream):
        raise ValueError('Responses stream contains unrelated response identity')
    items=[e.get('item') or {} for e in stream if e.get('type') in ('response.output_item.added','response.output_item.done')]
    if any(x.get('type') not in ('reasoning','message') or
           any(isinstance(y,dict) and y.get('type')=='refusal' for y in x.get('content') or [])
           for x in items):
        raise ValueError('Non-message provider output cannot qualify as a retained decision')
    active=None;seen=set();index=0;phase='header';message_count=0
    for e in stream:
        kind=e['type']
        if kind in ('response.created','response.in_progress'):
            r=e.get('response') or {}
            if (phase!='header' or r.get('error') is not None or r.get('status') not in ('in_progress','queued')
                    or r.get('model')!=created.get('model') or r.get('output') not in (None,[])):
                raise ValueError('Response status or identity changed')
            continue
        if kind=='response.metadata':
            if (set(e) not in ({'type','sequence_number','response_id','metadata'},{'type','sequence_number','response_id'})
                    or e.get('response_id')!=rid or not isinstance(e.get('metadata',{}),dict)):
                raise ValueError('Unbound Responses metadata')
            continue
        if kind=='response.output_item.added':
            phase='output';it=e['item'];iid=it.get('id')
            if active is not None or not iid or iid in seen or e.get('output_index')!=index:
                raise ValueError('Repeated or unrelated output item')
            if it.get('type')=='message':
                if (message_count or it.get('phase') not in ('commentary','final_answer') or it.get('role')!='assistant'
                        or (it.get('status')!='in_progress' and not (it.get('status')=='completed' and it.get('content')==[])) or it.get('content') not in (None,[])):
                    raise ValueError('Expected one original final assistant message')
                current_phase=it['phase']
                message_count+=int(current_phase=='final_answer')
                fragments=[]
            elif message_count or it.get('content') not in (None,[]):
                raise ValueError('Unrelated reasoning item')
            active=(iid,it['type'],index);seen.add(iid);index+=1;part_state=0;continue
        if active is None or e.get('output_index')!=active[2]:
            raise ValueError('Output event is not scoped to its active item')
        if kind=='response.output_item.done':
            it=e['item']
            if (it.get('id'),it.get('type'))!=active[:2] or (active[1]=='message' and part_state!=3):
                raise ValueError('Closed item is not the original active item')
            if active[1]=='message':
                parts=it.get('content') or []
                if (it.get('status')!='completed' or it.get('phase')!=current_phase
                        or it.get('role')!='assistant' or len(parts)!=1 or parts[0].get('type')!='output_text'
                        or parts[0].get('text')!=''.join(fragments)):
                    raise ValueError('Assistant item is not sealed under the same phase')
            active=None;continue
        if e.get('item_id')!=active[0]:
            raise ValueError('Output event belongs to another item')
        if active[1]=='reasoning':
            if not kind.startswith('response.reasoning_summary_'):
                raise ValueError('Unexpected event in opaque reasoning envelope')
            if e.get('summary_index')!=0:
                if not archived:
                    raise ValueError('Unexpected event in opaque reasoning envelope')
                if active[0] not in rechecked:
                    _sealed_summary_parts(stream, active[0])
                    rechecked.add(active[0])
            continue
        if e.get('content_index')!=0:
            raise ValueError('More than one public decision content part')
        if kind=='response.content_part.added' and part_state==0 and e.get('part',{}).get('type')=='output_text':
            part_state=1
        elif kind=='response.output_text.delta' and part_state==1 and isinstance(e.get('delta'),str):
            fragments.append(e['delta'])
        elif kind=='response.output_text.done' and part_state==1:
            if e.get('text')!=''.join(fragments):raise ValueError('Text differs from its stream')
            part_state=2
        elif kind=='response.content_part.done' and part_state==2 and e.get('part',{}).get('type')=='output_text':
            if e['part'].get('text')!=''.join(fragments):raise ValueError('Part differs from its stream')
            part_state=3
        else:
            raise ValueError('Unexpected public text event lifecycle')
    if active is not None or message_count!=1:
        raise ValueError('The public decision was never fully closed')


def recover_final_sse_item(call, ledger):
    """Recover a fully completed assistant item without inventing terminal usage."""
    import jsonschema
    from agent_retarget.astra_client import APPROVED_ROUTES, _invalid_constant

    message=ledger['transport_error']
    if message!='Responses stream ended without response.completed' and not (call/'RETAINED_FINAL_SSE_ITEM.json').is_file():
        raise ValueError('Legacy terminal requires the actual prior seal')
    if message not in ('Responses stream ended without response.completed','Malformed Responses stream UTF-8','Responses stream reported error'):
        raise ValueError('Not an interrupted response')
    if (ledger['status'] != 'invalid_response' or ledger.get('response_received')
            or ledger.get('http_request_started') is not True
            or ledger.get('transport_error') != message):
        raise ValueError('Expected the archived substantive SSE interruption')
    route = (ledger['provider'], ledger['base_url'], ledger['model'])
    target = ledger['request_target']
    if (route not in APPROVED_ROUTES or
            (target['provider'],target['base_url'],target['model']) != route
            or target['response_mode'] != 'sse'):
        raise ValueError('Retained assistant item does not belong to the authorized API request')
    paths = {'prompt.txt': 'prompt_sha256', 'input.json': 'input_sha256',
             'schema.json': 'schema_sha256', 'api_schema.json': 'api_schema_sha256',
             'stream_events.json': 'stream_events_sha256'}
    if any(digest(call/name) != ledger[key] for name,key in paths.items()):
        raise ValueError('Original exact SSE request or response evidence changed')
    if (digest(call/'dispatch_targets'/f"{ledger['request_uid']}.json") != ledger['request_target_sha256']
            or json.loads((call/'dispatch_target.json').read_text()) != target
            or ledger['dispatched_image_sha256'] != [r['sha256'] for r in ledger['evidence_images']]):
        raise ValueError('Changed transport target or image binding')
    stream = json.loads((call/'stream_events.json').read_text())
    error = json.loads((call/'error.json').read_text())
    if error['error'] != message or error['raw_response']['incomplete_stream_events'] != stream:
        raise ValueError('Incomplete stream bytes differ from the original error')
    raw_stream = stream
    if message=='Responses stream reported error':
        if stream[-1]!=dict(type='error',code='upstream_stream_read_error',sequence_number=0,param=None,message='Upstream response stream was interrupted'):
            raise ValueError('Unknown terminal')
        stream=stream[:-1]
    if stream[0]==dict(type='keepalive',sequence_number=2) and [e.get('sequence_number') for e in stream[1:3]]==[0,1]:
        if [e['type'] for e in stream[1:3]]!=['response.created','response.in_progress']:raise ValueError('Bad header')
        # Reorder exactly one inert keepalive. No token or model event moves relative to another.
        stream=stream[1:3]+stream[:1]+stream[3:]
    if set(stream[0])=={'type','headers'} and stream[0]['type']=='response.metadata' and isinstance(stream[0]['headers'],dict):
        stream=stream[1:]
    old=stream
    stream = canonical_response_events(old)
    saved_item = call/'RETAINED_FINAL_SSE_ITEM.json'
    prior_item = json.loads(saved_item.read_bytes()) if saved_item.is_file() else None
    archived = (isinstance(prior_item,dict) and not saved_item.is_symlink()
                and prior_item.get('schema')=='dex-retained-final-sse-assistant-item-v1'
                and prior_item.get('request_uid')==ledger['request_uid']
                and prior_item.get('source_stream_sha256')==ledger['stream_events_sha256'])
    sideband = stream is not old
    retained = call/'RETAINED_FINAL_SSE_ITEM.json'
    if (not sideband and retained.is_file() and raw_stream[0].get('type')=='response.metadata'
            and set(raw_stream[0])=={'type','headers'} and len(raw_stream)==len(stream)+1):
        previous=json.loads(retained.read_bytes())
        if (previous.get('provider_sideband_event_count')==1
                and previous.get('canonical_response_event_count')==len(stream)
                and previous.get('source_stream_sha256')==digest(call/'stream_events.json')):
            sideband=True
    if sideband or raw_stream is not old:
        _validate_closed_sideband_items([e for e in stream if e!=dict(type='keepalive',sequence_number=2)], archived=archived)
    seq = [r['sequence_number'] for r in stream]
    if any(type(n) is not int or n < 0 for n in seq):
        raise ValueError('Invalid SSE sequence number')
    if seq != list(range(len(stream))):
        # Only the numbering of the final public text may be sparse. Never
        # renumber, fill gaps or infer a provider terminal/usage record.
        if (target.get('provider') != 'gateway' or target.get('account_id') != 'gateway_profile'
                or target.get('model') not in ('model-prior','model-current')
                or ledger.get('stage') != 'reference.native_operation'
                or message != 'Responses stream ended without response.completed'
                or seq[:2] != [0, 1]
                or [e['type'] for e in stream[:2]] != ['response.created', 'response.in_progress']
                or any(e['type'] in ('response.created', 'response.in_progress') for e in stream[2:])
                or stream[-1]['type'] != 'response.output_item.done'):
            raise ValueError('Missing or repeated SSE events')
        _validate_closed_sideband_items(stream, archived=archived)
        final_id = stream[-1]['item']['id']
        for prev, cur in zip(stream, stream[1:]):
            step = cur['sequence_number'] - prev['sequence_number']
            if step != 1 and (step < 1 or cur['type'] != 'response.output_text.delta'
                    or not cur.get('delta') or cur.get('item_id') != final_id
                    or prev['type'] not in ('response.content_part.added', 'response.output_text.delta')
                    or prev.get('item_id') != final_id):
                raise ValueError('Gap outside the same completed assistant text')
    if any(r['type'] in ('response.completed','response.failed','response.incomplete','error') for r in stream):
        raise ValueError('Recorded terminal condition is inconsistent with the missing terminal event')
    created = stream[0]['response']
    if created['model'] not in target['accepted_response_models']:
        raise ValueError('Archived assistant item arrived from another model')
    completed = [r for r in stream if r['type']=='response.output_item.done' and
                 r['item'].get('role')=='assistant' and r['item'].get('type')=='message' and
                 r['item'].get('phase')=='final_answer' and r['item'].get('status')=='completed']
    if len(completed) != 1 or completed[0] != stream[-1]:
        raise ValueError('No one completed final assistant output item')
    item = completed[0]['item']
    item_id = item['id']
    if len(item['content']) != 1 or item['content'][0]['type'] != 'output_text':
        raise ValueError('Use one fully archived native text decision')
    text = item['content'][0]['text']
    content_done = [r['part']['text'] for r in stream if r['type']=='response.content_part.done' and
                    r.get('item_id')==item_id and r['part'].get('type')=='output_text']
    text_done = [r['text'] for r in stream if r['type']=='response.output_text.done' and r.get('item_id')==item_id]
    deltas = [r['delta'] for r in stream if r['type']=='response.output_text.delta' and r.get('item_id')==item_id]
    if content_done != [text] or text_done != [text] or ''.join(deltas) != text:
        raise ValueError('Saved event stream does not contain the exact complete final assistant text')
    decision = json.loads(text, parse_constant=_invalid_constant)
    jsonschema.validate(decision,json.loads((call/'schema.json').read_text()))
    evidence = dict(schema='dex-retained-final-sse-assistant-item-v1',
                    source_call_sha256=digest(call/'call.json'),
                    source_stream_sha256=digest(call/'stream_events.json'),
                    source_error_sha256=digest(call/'error.json'),
                    request_uid=ledger['request_uid'],response_id=created['id'],item_id=item_id,
                    output_item_sequence_number=completed[0]['sequence_number'],
                    decision_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    no_new_request=True,response_terminal_event_absent=True,provider_usage_known=False)
    if sideband:
        evidence['canonical_response_event_count']=len(stream)
        evidence['provider_sideband_event_count']=len(raw_stream)-len(stream)
    receipt=call/'RETAINED_FINAL_SSE_ITEM.json'
    if archived and (not receipt.is_file() or prior_item!=evidence):
        raise ValueError('Archived assistant evidence changed during recovery')
    if receipt.is_file() and json.loads(receipt.read_text())!=evidence:
        raise ValueError('Previously verified final assistant item changed')
    return decision,evidence


def empty_gateway(ledger, error):
    return bool(error and error.get("raw_response") == "" and not ledger.get("usage") and
                ledger.get("http_request_started") is True and
                ledger.get("provider_invocation_started") is True and
                ledger.get("status") == "transport_failed" and
                error.get("error") == ledger.get("transport_error") and
                error["error"] in ("Astra HTTP error 502", "Astra HTTP error 503", "Astra HTTP error 504"))


def pending_final(call, ledger, stage, number):
    """A crash between durable dispatch and receipt must not force another request."""
    import re
    import jsonschema
    if not (ledger and ledger.get('status')=='invalid_response'
            and ledger.get('transport_error')=='Responses stream ended without response.completed'
            and ledger.get('stage')==stage and ledger.get('round')==number
            and ledger.get('provider_invocation_committed') is True
            and not (call.parent/'program').exists()):
        return None
    uid=ledger.get('request_uid')
    if not isinstance(uid,str) or not re.fullmatch('[0-9a-f]{32}',uid):
        return None
    if any((call/key).exists()for key in ('response.json','decision.json','raw_response.txt',
                                         'response_retention.json','RETAINED_FINAL_SSE_ITEM.json')):
        return None
    try:
        if json.loads((call/'requests'/(uid+'.json')).read_bytes())!=ledger:
            return None
        decision, proof=recover_final_sse_item(call,ledger)
        raw=json.loads((call/'stream_events.json').read_bytes())
        # For a new proof require a single closed response and no tool or refusal.
        _validate_closed_sideband_items(canonical_response_events(raw))
        if (not isinstance(decision,dict) or not isinstance(decision.get('program'),str)
                or json.loads((call/'call.json').read_bytes())!=ledger):
            return None
        return proof
    except (OSError,KeyError,TypeError,ValueError,IndexError,AttributeError,jsonschema.ValidationError):
        return None
