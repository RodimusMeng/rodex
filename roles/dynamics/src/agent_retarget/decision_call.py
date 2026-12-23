"""Persist direct model evidence and apply the unchanged local decision contract."""
import json
import re
import time
import uuid
import hashlib
from dataclasses import dataclass
from pathlib import Path
import jsonschema
from . import astra_client
from .common import dump, digest, atomic_text


_RETAINED_REPLY_FILES=('decision.json','response.json','raw_response.txt','response_retention.json','stream_events.json')


@dataclass(frozen=True)
class PreparedRequest:
    """Verified immutable request inputs, not a cached scientific dependency."""
    directory: Path
    input_bytes: bytes
    schema_bytes: bytes
    prompt_bytes: bytes
    api_schema_bytes: bytes | None
    preparation_uid: str
    preparation_receipt: Path

    def hashes(self):
        values={'input_sha256':self.input_bytes, 'schema_sha256':self.schema_bytes,
                'prompt_sha256':self.prompt_bytes}
        if self.api_schema_bytes is not None:values['api_schema_sha256']=self.api_schema_bytes
        return {key:hashlib.sha256(value).hexdigest() for key,value in values.items()}


def prepare_request(directory, *, expected_sha256=None, visibility_attempts=3, visibility_delay_s=.05):
    """Read/seal inputs before any budget reservation or provider invocation.

    Only missing-file visibility is retried, finitely. Changed bytes are a hard
    failure. This never retries a network request, refunds a budget or resumes
    an old unanswered call. Legacy missing requests remain unknown.
    """
    directory=Path(directory).resolve()
    if type(visibility_attempts) is not int or not 1<=visibility_attempts<=3:
        raise ValueError('Request visibility reads are bounded to 1..3 attempts')
    expected=dict(expected_sha256 or {})
    uid=uuid.uuid4().hex
    receipt=directory/'request_preparation'/(uid+'.json')
    state=dict(schema='dex-request-preparation-v1',preparation_uid=uid,
        status='preflight_failed',provider_invocation_started=False,
        network_dispatch='not_started',expected_sha256=expected,
        scope='Input preflight boundary only; subsequent provider calls have separate request receipts',
        observed_sha256={},visibility_read_attempts={},prepared_unix_s=time.time())
    values={}
    names=['input.json','schema.json','prompt.txt']
    if 'api_schema.json' in expected or (directory/'api_schema.json').is_file():names.append('api_schema.json')
    try:
        if any((directory/name).exists() for name in _RETAINED_REPLY_FILES):
            raise ValueError('A retained model response cannot be redrawn; preserve and explicitly recover its evidence')
        for name in names:
            for attempt in range(visibility_attempts):
                state['visibility_read_attempts'][name]=attempt+1
                try:raw=(directory/name).read_bytes()
                except FileNotFoundError:
                    if attempt+1==visibility_attempts:raise
                    time.sleep(visibility_delay_s)
                else:break
            signature=hashlib.sha256(raw).hexdigest()
            state['observed_sha256'][name]=signature
            if name in expected and signature!=expected[name]:
                raise ValueError('Prepared model request input changed: '+name)
            values[name]=raw
        for name in ('input.json','schema.json','api_schema.json'):
            if name in values:json.loads(values[name])
        state['status']='prepared'
        dump(receipt,state)
    except Exception as exc:
        state.update(status='preflight_failed',error_type=type(exc).__name__,error=str(exc))
        try:dump(receipt,state)
        except Exception as recording_error:
            exc.add_note('Request preparation receipt could not be persisted: '+str(recording_error))
        raise
    return PreparedRequest(directory,values['input.json'],values['schema.json'],values['prompt.txt'],
        values.get('api_schema.json'),uid,receipt)


def preparation_reservation_failed(prepared, error, *, phase='reservation_failed'):
    """Record a failure before provider invocation; never undo its reservation."""
    state=dict(schema='dex-request-preparation-v1',preparation_uid=prepared.preparation_uid,
        status=phase,provider_invocation_started=False,network_dispatch='not_started',
        input_sha256=prepared.hashes(),error_type=type(error).__name__,error=str(error),
        budget_refunded=False,observed_unix_s=time.time())
    try:dump(prepared.preparation_receipt,state)
    except Exception as recording_error:
        error.add_note('Reservation failure receipt could not be persisted: '+str(recording_error))


def retry_kind(directory):
    """Classify retained transport evidence; never authorize a model redraw.

    Provider rejection permits an explicit continuation after its cause is
    resolved. Only an empty transport failure is eligible for automatic retry.
    """
    directory = Path(directory)
    if any((directory/name).exists() for name in _RETAINED_REPLY_FILES):
        return None
    try:
        call = json.loads((directory/'call.json').read_text())
        error = json.loads((directory/'error.json').read_text())
    except (OSError, ValueError):
        return None
    if call.get('status') == 'rate_limit_cooldown':
        rate = call.get('rate_limit') or {}
        transport = call.get('transport') or {}
        if (error == {'error':'Astra account-profile cooldown active','raw_response':None}
                and call.get('http_request_started') is False
                and rate.get('http_dispatched') is False
                and transport.get('events') == transport.get('wire_bytes') == 0
                and transport.get('terminal_completed') is False
                and call.get('usage') is None and not (directory.parent/'program').exists()):
            return 'local_cooldown'
        return None
    if astra_client.managed_throttle(call):
        return 'empty_transport'
    if call.get('status') != 'transport_failed' or 'raw_response' not in error:
        return None
    raw = error['raw_response']
    if raw is None:
        return 'empty_transport'
    match = re.fullmatch(r'Astra HTTP error (\d{3})', call.get('transport_error', ''))
    status = call.get('http_status', int(match[1]) if match else None)
    transport = call.get('transport') or {}
    if (status in {502, 503, 504} and raw == '' and type(transport) is dict
            and transport.get('mode') in ('responses_stream_requested', 'sse') and type(transport.get('events')) is int
            and transport['events'] == 0 and type(transport.get('wire_bytes')) is int
            and transport.get('wire_bytes') == 0 and transport.get('terminal_completed') is False
            and call.get('provider_invocation_committed') is True and call.get('usage') is None
            and call.get('network_dispatch') == 'response_received' and not (directory.parent/'program').exists()
            and error.get('error') == call.get('transport_error') and match and int(match[1]) == status):
        return 'empty_transport'
    if status not in {400, 401, 402, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504}:
        return None
    try:
        body = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(body, dict) or set(body)-{'error', 'request_id', 'id', 'code', 'message', 'status'}:
        return None
    # This service also uses a closed top-level balance-error envelope. It
    # contains no model answer and is eligible only for explicit continuation
    # after the account issue is resolved, never the automatic retry loop.
    if ('error' not in body and status in {402,403} and
            body.get('code') == 'INSUFFICIENT_BALANCE' and
            isinstance(body.get('message'),str) and body['message'].strip()):
        return 'provider_rejection'
    failure = body.get('error')
    if (not isinstance(failure, dict) or set(failure)-{'message', 'type', 'code', 'param'}
            or not isinstance(failure.get('message'), str)):
        return None
    return 'provider_rejection'


def run(prompt, directory, validator, *, images=None, timeout=300, metadata=None, prepared=None,
        infer=None, recover_request=False):
    directory = Path(directory).resolve()
    if not recover_request:
        from .storage_pressure import wait_for_storage
        wait_for_storage()
    started=time.monotonic()
    explicitly_prepared=prepared is not None
    prepared=prepare_request(directory) if prepared is None else prepared
    if not isinstance(prepared,PreparedRequest) or prepared.directory!=directory:
        raise ValueError('Prepared request belongs to a different call directory')
    if explicitly_prepared and prepared.prompt_bytes!=prompt.encode():
        raise ValueError('Dispatched prompt differs from the sealed request')
    if any((directory/name).exists() for name in _RETAINED_REPLY_FILES):
        raise ValueError('A retained model response cannot be redrawn; preserve and explicitly recover its evidence')
    infer = astra_client.infer if infer is None else infer
    if recover_request:
        ledger = json.loads((directory/'call.json').read_text())
        from .codex_stage_thread import PROTOCOL
        if (ledger.get('status') != 'codex_cli_failed'
                or ledger.get('request_target', {}).get('protocol') != PROTOCOL
                or any(ledger.get(key) != value for key, value in prepared.hashes().items())):
            raise ValueError('Recovery requires an unchanged interrupted Codex request')
    else:
        ledger = dict(metadata or {}, **prepared.hashes(), status='transport_failed',
                      validation_error=None, request_uid=uuid.uuid4().hex,
                      preparation_uid=prepared.preparation_uid,
                      provider_invocation_started=False,network_dispatch='not_started',
                      request_started_at_unix_s=time.time())
    from agent_retarget.case_phase_timing import active_phase
    if not recover_request and (phase := active_phase()):
        ledger['accounting_phase']=phase
    receipt=directory/'requests'/(ledger['request_uid']+'.json')
    # Retries still use the unchanged public request and logical-round policy.
    # Each physical request keeps a separate receipt even if call.json changes.
    try:
        if recover_request:
            if json.loads(receipt.read_text()) != ledger:
                raise ValueError('Original Codex request ledger changed')
        else:
            dump(receipt,dict(ledger,status='inflight'))
    except Exception as exc:
        preparation_reservation_failed(prepared,exc,phase='dispatch_receipt_failed')
        raise
    def save():
        ledger['request_wall_s']=time.monotonic()-started
        dump(receipt,ledger)
        dump(directory/'call.json',ledger)
    def preserve_failure(exc, status):
        ledger.update(status=status,error_type=type(exc).__name__)
        try:save()
        except Exception as recording_error:
            exc.add_note('Original request failure retained; receipt persistence also failed: '+str(recording_error))

    def freeze_target(target):
        if recover_request:
            raise ValueError('A recovered Codex reply must never dispatch again')
        target_receipt=directory/'dispatch_targets'/(ledger['request_uid']+'.json')
        dump(target_receipt,target)
        dump(directory/'dispatch_target.json',target)
        ledger.update(request_target=target,request_target_sha256=digest(target_receipt))
        dump(receipt,dict(ledger,status='inflight'))

    out = directory/'decision.json'
    try:
        # This marks the provider boundary, not proof of a wire request. Config,
        # image encoding or connection setup may fail inside infer().
        if not recover_request:
            ledger.update(provider_invocation_committed=True,network_dispatch='unknown_until_response')
            dump(receipt,dict(ledger,status='inflight'))
            ledger['provider_invocation_started']=True
        recovery_file=__import__('os').environ.get('DEX_RUA_RETAIN_SCENE_REPLY')
        if recovery_file and ledger.get('stage')=='reference.scene_review' and ledger.get('round')==0:
            recovery_record=json.loads(Path(recovery_file).read_text())
            origin=Path(recovery_record['parent_directory'])
            if any(digest(f)!=h for f,h in recovery_record['source_hashes'].items()):
                raise ValueError('Original scene response or request changed')
            saved=json.loads((origin/'call.json').read_text())
            if (saved['stage']!=ledger['stage'] or saved['round']!=0
                or any(saved.get(k)!=ledger.get(k) for k in ('prompt_sha256','input_sha256','schema_sha256','api_schema_sha256'))
                or saved['dispatched_image_sha256']!=[digest(p) for p in images or []]):
                raise ValueError('Scene response requires the exact original stage request and images')
            target=astra_client.load_config().target()
            if any(saved['request_target'].get(k)!=v for k,v in target.items()):
                raise ValueError('Original scene response belongs to a different route')
            raw=json.loads((origin/'response.json').read_text())
            events=json.loads((origin/'stream_events.json').read_text())
            if events[-1].get('type')!='response.completed' or events[-1].get('response')!=raw or raw['id']!=recovery_record['response_id']:
                raise ValueError('Missing completed original scene response')
            text=astra_client.extract_text(raw)
            if json.loads(text)!=recovery_record['decision']:
                raise ValueError('Retained decision changed')
            freeze_target(saved['request_target'])
            ledger.update(recovered_response=str(origin),provider_invocation_started=False,provider_invocation_committed=False)
            result={k:saved[k] for k in ('provider','base_url','model','latency_s','usage','transport','response_target','dispatched_image_sha256')}
            result.update(http_request_started=False,text=text,raw_response=raw,stream_events=events)
        elif prepared.api_schema_bytes is not None:
            result=infer(prompt,images=images,timeout=timeout,output_schema=json.loads(prepared.api_schema_bytes),before_dispatch=freeze_target)
        else:result = infer(prompt, images=images, timeout=timeout,before_dispatch=freeze_target)
        if recover_request and (result.get('transport', {}).get('new_invocation') is not False
                                or result.get('request_target') != ledger['request_target']):
            raise ValueError('Codex recovery did not return the retained turn')
    except astra_client.AstraError as exc:
        ledger.update(exc.provenance, status=exc.status, transport_error=str(exc))
        if getattr(exc,'stream_events',None):
            dump(directory/'stream_events.json',exc.stream_events)
            ledger['stream_events_sha256']=digest(directory/'stream_events.json')
        if exc.raw_response is not None:ledger['network_dispatch']='response_received'
        try:dump(directory/'error.json', {'error': str(exc), 'raw_response': exc.raw_response})
        except Exception as recording_error:exc.add_note('Transport error evidence persistence failed: '+str(recording_error))
        preserve_failure(exc,exc.status)
        raise RuntimeError('Astra call failed; see saved error, no silent fallback') from exc
    except Exception as exc:
        preserve_failure(exc,'host_error')
        raise
    ledger.update({k: result[k] for k in ('provider', 'base_url', 'model', 'latency_s', 'usage')})
    if result.get('transport') is not None:ledger['transport']=result['transport']
    if result.get('response_target') is not None:ledger['response_target']=result['response_target']
    for key in ('concurrency','http_request_started','dispatched_image_sha256'):
        if key in result:ledger[key]=result[key]
    ledger.update(network_dispatch='response_received',response_received=True,
                  substantive_answer_received=bool(result['text'].strip()))
    try:
        if result.get('stream_events'):
            dump(directory/'stream_events.json',result['stream_events'])
            ledger['stream_events_sha256']=digest(directory/'stream_events.json')
        dump(directory/'response.json', result['raw_response'])
        atomic_text(directory/'raw_response.txt',result['text'])
    except Exception as exc:
        # Preserve the already received answer through the existing evidence
        # writer even if one conventional output name cannot be committed.
        try:dump(directory/'response_retention.json',dict(raw_response=result['raw_response'],
            text=result['text'],usage=result['usage'],original_error=f'{type(exc).__name__}: {exc}',
            new_model_call=False))
        except Exception as recording_error:exc.add_note('Response retention also failed: '+str(recording_error))
        preserve_failure(exc,'evidence_persistence_failed')
        raise
    ledger['status']='response_received'
    try:save()
    except Exception as exc:
        preserve_failure(exc,'evidence_persistence_failed')
        raise
    try:
        value = json.loads(result['text'], parse_constant=astra_client._invalid_constant)
    except (ValueError, TypeError) as exc:
        ledger.update(status='invalid_response', validation_error=str(exc))
        preserve_failure(exc,'invalid_response')
        raise RuntimeError('Astra returned invalid JSON; no silent fallback') from exc
    try:
        if 'dispatched_image_sha256' in ledger and 'evidence_images' in ledger:
            expected=[row['sha256'] for row in ledger['evidence_images']]
            if ledger['dispatched_image_sha256']!=expected:
                raise ValueError('Actual Responses image bytes differ from the sealed attachment receipt')
        jsonschema.validate(value, json.loads(prepared.schema_bytes))
        value = validator(value)
    except (ValueError, TypeError, jsonschema.ValidationError) as exc:
        ledger.update(status='validation_failed', validation_error=str(exc))
        preserve_failure(exc,'validation_failed')
        raise RuntimeError('Astra decision validation failed; no silent fallback') from exc
    except Exception as exc:
        preserve_failure(exc,'host_error')
        raise
    try:
        dump(out, value)
        ledger['status'] = 'complete'
        save()
    except Exception as exc:
        preserve_failure(exc,'evidence_persistence_failed')
        raise
    return value


def _verify_storage_retained_response(directory, call, response):
    """Validate the provider's final response preserved by the storage fallback."""
    archive = directory/'response_retention.json'
    original = directory/'requests'/(call['request_uid']+'.json')
    assert digest(archive) == call['retained_storage_response_sha256']
    retained = json.loads(archive.read_bytes())
    prior = json.loads(original.read_bytes())
    assert prior['status'] == 'evidence_persistence_failed'
    assert prior['provider_invocation_committed'] is True
    assert prior['http_request_started'] is True
    assert prior['response_received'] is True
    assert prior['substantive_answer_received'] is True
    assert prior['network_dispatch'] == 'response_received'
    assert not prior.get('stream_events_sha256') and not (directory/'stream_events.json').exists()
    assert prior['transport']['terminal_completed'] is True
    assert call == dict(prior, status='complete', retained_storage_response_sha256=digest(archive))
    assert retained['original_error'] == 'OSError: [Errno 122] Disk quota exceeded'
    assert retained['new_model_call'] is False and retained['raw_response'] == response
    assert retained['text'] == (directory/'raw_response.txt').read_text()
    assert retained['usage'] == prior['usage'] == response.get('usage')


def audit_provenance(directory, call, *, retained_history_root=None):
    """Check retained transport evidence and return its actual parsed answer.

    decision.json is a derived convenience, not proof that an answer existed.
    A retained HTTP response plus exact raw text and completed call still prove
    the answer when that convenience file was not retained. Never rewrite it or
    authorize a redraw because one filename is absent.
    """
    directory = Path(directory)
    if call['status'] != 'complete':
        receipt = directory/'RETAINED_FINAL_SSE_ITEM.json'
        if not receipt.is_file():
            raise ValueError('Retained round has neither a completed response nor a verified final SSE item')
        from .rua.retained_sse import recover_final_sse_item
        decision, _ = recover_final_sse_item(directory, call)
        return decision
    if 'provider' not in call:
        # Historical evidence remains in its original format and is never rewritten.
        assert call['returncode'] == 0
        return json.loads((directory/'decision.json').read_text())
    route=(call['provider'],call['base_url'],call['model'])
    from .codex_prelude_transport import ROUTE as codex_route, TARGET as codex_target
    from .codex_stage_thread import PROTOCOL
    # Retained, successfully completed Sol turns are readable only. Dispatch remains pinned to Astra.
    if route == ('codex_cli','codex://local','model-secondary') and call.get('status')=='complete':
        codex_route=route
        codex_target=dict(codex_target,model=route[2],accepted_response_models=[route[2]])
    assert route == codex_route or route in astra_client.APPROVED_ROUTES
    target=call.get('request_target')
    if target is not None:
        assert (target['provider'],target['base_url'],target['model']) == route
        if route == codex_route:
            if target.get('protocol') == PROTOCOL:
                expected = dict(codex_target, protocol=PROTOCOL,
                    fresh_context=target['logical_round'] == 0,
                    logical_round=target['logical_round'], stage_scope_sha256=target['stage_scope_sha256'])
                if 'reasoning_effort' in target:
                    assert target['reasoning_effort'] == 'high'
                    expected['reasoning_effort'] = 'high'
                assert target == expected
                assert type(target['logical_round']) is int and target['logical_round'] >= 0
                assert re.fullmatch(r'[0-9a-f]{64}', target['stage_scope_sha256'])
            else:
                assert target == codex_target
        else:
            assert target['endpoint'] == call['base_url']+'/responses'
            assert target['protocol'] == 'responses' and target['response_mode'] in ('json','sse')
            assert target['accepted_response_models'] == list(astra_client.APPROVED_ROUTES[route])
            if 'developer_prefix_sha256' in target:
                prefix,separator,_=(directory/'prompt.txt').read_text().partition('\nCURRENT ROUND INPUT:\n')
                assert separator and hashlib.sha256(prefix.encode()).hexdigest()==target['developer_prefix_sha256']
                assert call['dispatched_image_sha256']==[row['sha256'] for row in call['evidence_images']]
        if 'role_event_sha256' in target:
            from .rua.responses_history import audit_event
            audit_event(directory,call,target,history_root=retained_history_root)
        target_receipt=directory/'dispatch_targets'/(call['request_uid']+'.json')
        assert digest(target_receipt) == call['request_target_sha256']
        assert json.loads(target_receipt.read_text()) == target
        assert json.loads((directory/'dispatch_target.json').read_text()) == target
    elif call['provider'] != 'alternate':
        raise AssertionError('New provider evidence requires a frozen dispatch target')
    assert call['prompt_sha256'] == digest(directory/'prompt.txt')
    for name,field in [('input.json','input_sha256'),('schema.json','schema_sha256')]:
        if call.get(field):assert call[field]==digest(directory/name)
    if call.get('api_schema_sha256'):assert call['api_schema_sha256']==digest(directory/'api_schema.json')
    response = json.loads((directory/'response.json').read_text())
    if route == codex_route:
        assert response['provider'] == codex_route[0] and response['model'] == codex_route[2]
        assert response['thread_id']
        if target and target.get('protocol') == PROTOCOL:
            for key in ('fresh_context', 'logical_round', 'stage_scope_sha256'):
                assert response[key] == target[key]
            assert response['parent_thread_id'] == (None if target['fresh_context'] else response['thread_id'])
        else:
            assert response['fresh_context'] is True
    if call['provider'] == 'nvidia':
        limit=target.get('max_concurrent_requests')
        if limit is None:
            assert astra_client.formal_responses(target) and 'concurrency' not in call
        else:
            assert type(limit) is int and 1 <= limit <= (20 if astra_client.formal_responses(target) else 15)
            assert call['concurrency']['max_concurrent_requests'] == limit
        assert call['response_target']['endpoint'] == target['endpoint']
        assert call['response_target']['model'] == response.get('model')
        assert response.get('model') in target['accepted_response_models']
        assert response.get('status') == 'completed'
        if target['response_mode'] == 'sse':
            assert call['transport']['terminal_completed']
            if not call.get('stream_events_sha256'):
                _verify_storage_retained_response(directory, call, response)
    text = (directory/'raw_response.txt').read_bytes().decode('utf-8')
    assert astra_client.extract_text(response) == text
    value=json.loads(text,parse_constant=astra_client._invalid_constant)
    jsonschema.validate(value,json.loads((directory/'schema.json').read_text()))
    if (directory/'decision.json').is_file():
        assert value == json.loads((directory/'decision.json').read_text())
    assert call['usage'] == response.get('usage')
    if call.get('stream_events_sha256'):
        assert digest(directory/'stream_events.json')==call['stream_events_sha256']
        events=json.loads((directory/'stream_events.json').read_text())
        assert events[-1]['type']=='response.completed' and events[-1]['response']==response
    return value
