import hashlib
import json


def output_limit_fragment(model_dir):
    """Verify a terminal output-limit response and return only its incomplete public final item."""
    from agent_retarget.common import digest
    from agent_retarget.astra_client import APPROVED_ROUTES

    def read(name):
        return json.loads((model_dir / name).read_bytes())

    ledger = read('call.json')
    error = read('error.json')
    reason = 'Responses stream reported response.incomplete'
    if (ledger.get('status') != 'invalid_response' or ledger.get('transport_error') != reason
            or error.get('error') != reason or ledger.get('provider_invocation_committed') is not True
            or ledger.get('network_dispatch') != 'response_received'
            or (model_dir.parent / 'program').exists()
            or any((model_dir / name).exists() for name in
                   ('decision.json', 'response.json', 'raw_response.txt', 'response_retention.json'))):
        raise ValueError('Expected an unexecuted provider output-limit interruption')
    target = ledger['request_target']
    route = tuple(ledger[key] for key in ('provider', 'base_url', 'model'))
    uid = ledger['request_uid']
    if (route not in APPROVED_ROUTES or tuple(target[k] for k in ('provider','base_url','model')) != route
            or target.get('response_mode') != 'sse' or read('dispatch_target.json') != target
            or digest(model_dir / 'dispatch_targets' / (uid+'.json')) != ledger['request_target_sha256']
            or read('requests/'+uid+'.json') != ledger
            or digest(model_dir / 'stream_events.json') != ledger['stream_events_sha256']):
        raise ValueError('Retained request, route or stream identity changed')
    events = read('stream_events.json')
    if (not events or error.get('raw_response') != {'incomplete_stream_events':events}
            or any(event.get('sequence_number') != i for i,event in enumerate(events))
            or events[0].get('type') != 'response.created' or events[-1].get('type') != 'response.incomplete'
            or any(event['type'] in ('response.completed','response.failed','response.incomplete','error')
                   for event in events[:-1])):
        raise ValueError('Unbound, partial or conflicting provider terminal sequence')
    response = events[-1]['response']
    if (response['id'] != events[0]['response']['id'] or response.get('error') is not None
            or response.get('status') != 'incomplete' or response.get('incomplete_details') != {'reason':'max_output_tokens'}
            or response.get('model') not in target['accepted_response_models']):
        raise ValueError('Terminal event does not confirm the original model and output limit')
    items = response['output']
    if any(item.get('type') not in ('reasoning','message') for item in items):
        raise ValueError('Unresolved tool output cannot continue as assistant text')
    finals = [item for item in items if item.get('type') == 'message' and item.get('phase') == 'final_answer']
    if (len(finals) != 1 or finals[0] != items[-1] or finals[0].get('role') != 'assistant'
            or finals[0].get('status') != 'incomplete'):
        raise ValueError('A single unfinished final assistant message is required')
    item = finals[0]
    parts = item['content']
    if len(parts) != 1 or parts[0].get('type') != 'output_text' or not parts[0].get('text'):
        raise ValueError('Incomplete assistant item has no retained final text')
    value = parts[0]['text']
    deltas = ''.join(e['delta'] for e in events if e['type'] == 'response.output_text.delta' and e.get('item_id') == item['id'])
    done = [e['text'] for e in events if e['type'] == 'response.output_text.done' and e.get('item_id') == item['id']]
    if (deltas != value or done != [value] or
            [e['item'] for e in events if e['type']=='response.output_item.done' and e['item'].get('id') == item['id']] != [item]):
        raise ValueError('Final item bytes disagree with their response events')
    return dict(request_uid=uid, response_id=response['id'], stream_sha256=ledger['stream_events_sha256'],
                final_text_sha256=hashlib.sha256(value.encode()).hexdigest(), incomplete_output_text=value,
                usage={k:v for k,v in (response.get('usage') or {}).items() if k != 'attribution'},
                original_request_replayed=False, completed_response=False,
                scope='Unexecuted partial final output, retained as evidence. Complete the remaining analysis and submit a concise, independently authored program under the original schema and remaining budget.')
