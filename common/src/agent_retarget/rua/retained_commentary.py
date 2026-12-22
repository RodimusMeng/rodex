"""Recognize an explicitly sealed commentary item in a non-final Responses stream.

Public text is retained as evidence only. It never supplies a model decision,
program execution, or request completion receipt. Any final/tool/provider event,
unknown framing, or mismatch rejects this distinct continuation path.
"""
from pathlib import Path
import hashlib
import json
import re

from agent_retarget.common import digest


def _text_part(content, text):
    return (isinstance(content, dict) and content.get('type') == 'output_text'
            and content.get('text') == text and content.get('annotations') in (None, [])
            and content.get('logprobs') in (None, []))


def _interrupted_message(call, error, *, partial_final):
    """Return exact public commentary evidence, or None for an ineligible stream."""
    if not isinstance(call, dict) or not isinstance(error, dict):
        return None
    if (call.get('status') != 'invalid_response'
            or error.get('error') != 'Responses stream ended without response.completed'
            or call.get('provider_invocation_started') is not True
            or call.get('provider_invocation_committed') is not True
            or call.get('network_dispatch') != 'response_received'
            or not call.get('stream_events_sha256')):
        return None
    raw = error.get('raw_response')
    transport = call.get('transport') or {}
    if (not isinstance(raw, dict) or set(raw) != {'incomplete_stream_events'}
            or transport.get('terminal_completed') is not False):
        return None
    events = raw['incomplete_stream_events']
    if not isinstance(events, list) or not events or transport.get('events') != len(events):
        return None
    if not all(isinstance(event, dict) and event.get('sequence_number') == i for i, event in enumerate(events)):
        return None
    response_id = None
    active = None
    next_index = 0
    sealed = []
    opaque = False
    for index, event in enumerate(events):
        kind = event.get('type')
        if kind in ('response.created', 'response.in_progress', 'response.queued'):
            response = event.get('response')
            if (next_index != 0 or active is not None or not isinstance(response, dict)
                    or response.get('error') is not None or response.get('output') not in (None, [])
                    or response.get('status') not in ('in_progress', 'queued') or not response.get('id')):
                return None
            if index == 0 and kind != 'response.created':
                return None
            if response_id is not None and response_id != response['id']:
                return None
            response_id = response['id']
            continue
        if response_id is None:
            return None
        if kind == 'response.output_item.added':
            item = event.get('item')
            if (active is not None or not isinstance(item, dict) or not item.get('id')
                    or event.get('output_index') != next_index):
                return None
            item_type = item.get('type')
            if item_type == 'reasoning':
                if item.get('summary') not in (None, []) or item.get('content') not in (None, []):
                    return None
                opaque |= bool(item.get('encrypted_content'))
            elif item_type == 'message':
                if (item.get('phase') != ('final_answer' if partial_final else 'commentary') or item.get('role') != 'assistant'
                        or item.get('status') != 'in_progress' or item.get('content') not in (None, [])):
                    return None
            else:
                return None
            active = dict(id=item['id'], kind=item_type, index=next_index, part_started=False,
                          text_done=False, part_done=False, chunks=[])
            next_index += 1
            continue
        if active is None or event.get('output_index') != active['index']:
            return None
        if kind == 'response.output_item.done':
            item = event.get('item')
            if not isinstance(item, dict) or item.get('id') != active['id'] or item.get('type') != active['kind']:
                return None
            if active['kind'] == 'reasoning':
                if item.get('summary') not in (None, []) or item.get('content') not in (None, []):
                    return None
                opaque |= bool(item.get('encrypted_content'))
            else:
                text = ''.join(active['chunks'])
                content = item.get('content')
                if (not active['part_done'] or not text or item.get('phase') != 'commentary'
                        or item.get('role') != 'assistant' or item.get('status') != 'completed'
                        or not isinstance(content, list) or len(content) != 1 or not _text_part(content[0], text)):
                    return None
                sealed.append(dict(item_id=active['id'], output_index=active['index'],
                                   public_text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest()))
            active = None
            continue
        if (active['kind'] != 'message' or event.get('item_id') != active['id']
                or event.get('content_index') != 0):
            return None
        if kind == 'response.content_part.added':
            if active['part_started'] or not _text_part(event.get('part'), ''):
                return None
            active['part_started'] = True
        elif kind == 'response.output_text.delta':
            if not active['part_started'] or active['text_done'] or not isinstance(event.get('delta'), str):
                return None
            active['chunks'].append(event['delta'])
        elif kind == 'response.output_text.done':
            if not active['part_started'] or active['text_done'] or event.get('text') != ''.join(active['chunks']):
                return None
            active['text_done'] = True
        elif kind == 'response.content_part.done':
            if (not active['text_done'] or active['part_done']
                    or not _text_part(event.get('part'), ''.join(active['chunks']))):
                return None
            active['part_done'] = True
        else:
            return None
    if partial_final:
        if (sealed or active is None or active['kind'] != 'message' or not active['chunks']
                or active['text_done'] or active['part_done'] or events[-1]['type'] != 'response.output_text.delta'):
            return None
        text = ''.join(active['chunks'])
        if not text:
            return None
        # Bind the partial public bytes without presenting them as an answer or executing them.
        return dict(fragment_kind='unsealed_final_text', response_id=response_id, event_count=len(events),
                    item_id=active['id'], output_index=active['index'], incomplete_text_bytes=len(text.encode()),
                    partial_final_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    completed_response=False, tool_items_executed=False, original_request_replayed=False,
                    scope='A final response was interrupted before completion. Its original stream remains archived. '
                          'Answer the unfinished step using the last verified public observations and tool results.')
    # No unfinished commentary and no final item are accepted here. A later, unsealed
    # reasoning item in the same stream is deliberately not interpreted or disclosed.
    if not sealed or (active is not None and active['kind'] != 'reasoning'):
        return None
    text = '\n'.join(item['public_text'] for item in sealed)
    return dict(incomplete_output_text=text, visible_reasoning_summary='', opaque_reasoning_present=opaque,
                public_commentary_items=sealed, public_commentary_sha256=hashlib.sha256(text.encode()).hexdigest(),
                response_id=response_id, event_count=len(events), fragment_kind='sealed_public_commentary_nonterminal',
                completed_response=False, final_item_present=False, original_request_replayed=False,
                tool_items_executed=False,
                scope='Exact public commentary, retained as inert evidence. No response.completed or final decision exists. Text/code within commentary is not an executable proposal. Produce a new validated decision; do not execute the retained commentary or claim opaque reasoning recovered.')


def sealed_commentary_fragment(call, error):
    return _interrupted_message(call, error, partial_final=False)


def sealed_commentary_receipt(failed, *, partial_final=False):
    """Verify source request and committed transport ledger before exposing an exact public fragment."""
    failed = Path(failed).resolve()
    if any((failed / name).exists() for name in ('decision.json', 'response.json', 'raw_response.txt', 'response_retention.json')) or (failed.parent / 'program').exists():
        raise ValueError('A retained decision or executed program cannot be treated as incomplete commentary')
    call_path, error_path, stream = failed / 'call.json', failed / 'error.json', failed / 'stream_events.json'
    call, error = json.loads(call_path.read_text()), json.loads(error_path.read_text())
    fragment = _interrupted_message(call, error, partial_final=partial_final)
    if fragment is None:
        raise ValueError('Original stream does not match the explicitly requested public interruption type')
    uid = call.get('request_uid')
    if not isinstance(uid, str) or not re.fullmatch(r'[0-9a-f]{32,64}', uid):
        raise ValueError('Original request identity is absent')
    request = failed / 'requests' / (uid + '.json')
    target = failed / 'dispatch_targets' / (uid + '.json')
    if json.loads(request.read_text()) != call:
        raise ValueError('Original committed request ledger differs')
    from agent_retarget.astra_client import APPROVED_ROUTES
    target_value = json.loads(target.read_bytes())
    route = tuple(call.get(k) for k in ('provider','base_url','model'))
    if (route not in APPROVED_ROUTES or target_value != call.get('request_target')
            or route != tuple(target_value.get(k) for k in ('provider','base_url','model'))):
        raise ValueError('The partial public response does not belong to the original approved request route')
    bound = {stream: 'stream_events_sha256', target: 'request_target_sha256',
             failed / 'input.json': 'input_sha256', failed / 'prompt.txt': 'prompt_sha256',
             failed / 'schema.json': 'schema_sha256', failed / 'api_schema.json': 'api_schema_sha256'}
    if any(call.get(field) != digest(path) for path, field in bound.items()):
        raise ValueError('Original request or retained stream bytes changed')
    if json.loads(stream.read_text()) != error['raw_response']['incomplete_stream_events']:
        raise ValueError('Error payload does not bind the original stream')
    paths = [call_path, error_path, request, *bound]
    attached = failed / 'ATTACHED_IMAGES.json'
    if partial_final:
        events = error['raw_response']['incomplete_stream_events']
        current_target = failed / 'dispatch_target.json'
        if (json.loads(current_target.read_bytes()) != target_value or target_value.get('response_mode') != 'sse'
                or events[0]['response'].get('model') not in target_value['accepted_response_models']):
            raise ValueError('Interrupted final text does not match the dispatched model and transport')
        attachment = json.loads(attached.read_bytes())
        rows = [{'handle': entry['record']['image_handle'], 'sha256': entry['record']['image_sha256']}
                for entry in attachment['images']]
        if (attachment['model_input_sha256'] != call['input_sha256'] or rows != call['evidence_images']
                or call['dispatched_image_sha256'] != [row['sha256'] for row in rows]):
            raise ValueError('Interrupted final text image evidence differs from the dispatched input')
        paths.append(current_target)
    if attached.is_file():
        paths.append(attached)
    return dict(**fragment, request_uid=uid, stream_sha256=digest(stream),
                source_call_sha256=digest(call_path), source_error_sha256=digest(error_path),
                evidence_sha256={str(path): digest(path) for path in paths})
