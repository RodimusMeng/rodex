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


def rejected_trace_receipt(folder, n):
    """A completed Gateway response with a rejected envelope. Never use the deltas as a decision."""
    import re
    from hashlib import sha256
    model = folder/'model'
    if n <= 0 or (folder/'program').exists() or any((model/file).exists() for file in
            ('decision.json', 'error.json', 'RETAINED_FINAL_SSE_ITEM.json', 'program.py',
             'response_retention.json', 'RECEIVED_IMAGES.json')):
        return None
    try:
        c = read(model/'call.json')
        wire, target, uid = c['transport'], c['request_target'], c['request_uid']
        if (not re.fullmatch('[0-9a-f]{32}',uid) or c['round']!=n or c['stage']!='reference.native_operation'
                or c['status']!='invalid_response' or c['error_type']!='JSONDecodeError'
                or c.get('transport_error') or c.get('http_status') not in (None,200)
                or not all(c[k] is True for k in ('generated_program','provider_invocation_committed',
                    'http_request_started','response_received','substantive_answer_received'))
                or c['network_dispatch']!='response_received' or wire['terminal_completed'] is not True
                or target['account_id']!='gateway_profile' or target['provider']!='gateway'
                or target['model'] not in ('model-prior','model-current') or target['response_mode']!='sse'
                or any(c[k]!=target[k] for k in ('provider','base_url','model'))
                or c['response_target']!={'endpoint':target['endpoint'],'model':target['model']}
                or read(model/'dispatch_target.json')!=target
                or digest(model/'RESPONSES_EVENT.json')!=target['role_event_sha256']):
            return None
        for name, data in [('requests',c),('dispatch_targets',target)]:
            f = model/name/(uid+'.json')
            if list((model/name).iterdir())!=[f] or read(f)!=data:
                return None
        if digest(f)!=c['request_target_sha256']:
            return None
        for name in ('input.json','prompt.txt','schema.json','api_schema.json','stream_events.json'):
            if digest(model/name)!=c[name.split('.')[0]+'_sha256']:
                return None
        events, reply = read(model/'stream_events.json'), read(model/'response.json')
        if (len(events)!=wire['events'] or events[0]['type']!='response.created'
                or events[0]['response']['id']!=reply['id'] or events[-1]['type']!='response.completed'
                or events[-1]['response']!=reply or reply['status']!='completed'
                or reply.get('error') is not None or reply.get('incomplete_details') is not None
                or reply['model']!=target['model'] or not c.get('usage') or reply['usage']!=c['usage']
                or any(a['sequence_number']>b['sequence_number'] or
                      (a['sequence_number']==b['sequence_number'] and not
                       (a.get('type')=='response.output_text.delta' and b.get('type')=='response.output_text.done'
                        and all(a.get(k)==b.get(k) for k in ('item_id','content_index','output_index'))))
                      for a,b in zip(events,events[1:]))):
            return None
        fmt=reply['text']['format']
        if (fmt['type']!='json_schema' or fmt['strict'] is not True or fmt['schema']!=read(model/'api_schema.json')
                or fmt['schema']!=read(model/'schema.json') or fmt['schema']['required']!=['explanation','program']):
            return None
        allowed={'response.'+typ for typ in ('created','in_progress','output_item.added','output_item.done',
            'content_part.added','content_part.done','output_text.delta','output_text.done',
            'reasoning_summary_part.added','reasoning_summary_text.delta','reasoning_summary_text.done',
            'reasoning_summary_part.done')}
        if any(e['type'] not in allowed or (e.get('item') or {}).get('type') not in (None,'reasoning','message')
               or e.get('response_id', reply['id'])!=reply['id'] or (e.get('response') or {}).get('id',reply['id'])!=reply['id']
               for e in events[:-1]):
            return None
        output=reply['output']
        msg=output[-1]
        if (any(v['type']!='reasoning' and not (v['type']=='message' and v.get('phase')=='commentary'
                    and v.get('role')=='assistant' and v.get('status')=='completed'
                    and all(c.get('type')=='output_text' for c in v.get('content',[]))) for v in output[:-1]) or msg['type']!='message'
                or msg['role']!='assistant' or msg['phase']!='final_answer' or msg['status']!='completed'
                or len(msg['content'])!=1 or msg['content'][0]['type']!='output_text'
                or [e['item'] for e in events if e['type']=='response.output_item.done' and e['item']['type']=='message']!=[v for v in output if v['type']=='message']):
            return None
        raw=msg['content'][0]['text']
        final_events=[e for e in events if e.get('item_id')==msg['id']]
        if (raw.encode()!=(model/'raw_response.txt').read_bytes() or len(raw.encode())>96000
                or not raw.endswith(('\\n','\"')) or not re.match(r'^\s*\{\s*"explanation"\s*:',raw)
                or any(e['item_id']!=msg['id'] or e['content_index']!=0 or e['output_index']!=len(output)-1
                       for e in final_events if e['type'].startswith(('response.output_text.', 'response.content_part.')))
                or [e['text'] for e in final_events if e['type']=='response.output_text.done']!=[raw]
                or [e['part']['text'] for e in final_events if e['type']=='response.content_part.done']!=[raw]):
            return None
        try:
            json.loads(raw)
            return None
        except json.JSONDecodeError as err:
            if str(err)!=c['validation_error']:return None
            missing_close=err.msg=="Expecting ',' delimiter" and err.pos==len(raw) and raw.endswith('"')
            if not missing_close and err.msg!='Unterminated string starting at':
                return None
        delta=''.join(e['delta'] for e in final_events if e['type']=='response.output_text.delta')
        if missing_close:
            # Detect the rejected envelope only. Never return, store or execute a patched decision.
            if delta!=raw:
                # The provider's terminal JSON and its streamed text can
                # disagree. A valid streamed decision must stay available
                # for its existing retained-answer reader. Only an equally
                # rejected delta permits a new model correction.
                try:
                    json.loads(delta)
                    return None
                except json.JSONDecodeError:
                    pass
            if not raw.rstrip().endswith('"'):return None
            pairs=json.loads(raw+'}',object_pairs_hook=list)
            if (len(pairs)!=2 or [k for k,v in pairs]!=['explanation','program']
                    or not all(isinstance(v,str) for k,v in pairs)):return None
        elif not delta.startswith(raw) or not re.fullmatch('# cx-trace-[a-f0-9]{16}"}',delta[len(raw):]):
            return None
        return dict(request_uid=uid, response_id=reply['id'], call_sha256=digest(model/'call.json'),
                    raw_sha256=digest(model/'raw_response.txt'), response_sha256=digest(model/'response.json'),
                    stream_sha256=c['stream_events_sha256'], deltas_sha256=sha256(delta.encode()).hexdigest(),
                    original_prompt_sha256=c['prompt_sha256'], rejection=c['validation_error'], usage=c['usage'],
                    completed_response=True, original_decision_accepted=False, original_program_executed=False)
    except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError,OverflowError,RecursionError):
        return None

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
                            and (last.get('error') or {})=={'code':'upstream_stream_break','message':'Upstream stream ended prematurely; safe to retry'})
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


def _terminal_bind(p):
    p=Path(p).resolve(strict=True)
    return dict(path=str(p),sha256=digest(p))

_TERMINAL_CODES={'lens_first_output_timeout','codex_first_output_timeout'}
def _route(x):
 t=x.get('request_target',{})
 return (t.get('provider'),t.get('account_id'))==('gateway','gateway_profile') and t.get('model') in ('model-prior','model-current')
def _empty_http(x,n):
 w=x.get('transport',{})
 return (x.get('round')==n and x.get('status')=='transport_failed' and x.get('http_status')==504 and x.get('transport_error')=='Astra HTTP error 504' and x.get('usage') is None and x.get('substantive_answer_received') is not True and not x.get('stream_events_sha256') and x.get('provider_invocation_committed') is True and x.get('http_request_started') is True and x.get('network_dispatch')=='response_received' and _route(x) and w.get('events')==w.get('wire_bytes')==0 and w.get('terminal_completed') is False)
def _timeout(error):
 return isinstance(error,dict) and error=={'type':'api_error','message':'Lens upstream request failed','code':error.get('code')} and error.get('code') in _TERMINAL_CODES
def _explicit_transient_before_answer(packet,n,*,allow_archived=True):
 try:
  p=Path(packet).resolve(strict=True)
  if (p.parent/'program').exists() or any((p/x).exists() for x in ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json','response_retention.json')):return None
  c=read(p/'call.json');e=read(p/'error.json');w=c['transport'];u=c['request_uid']
  if (c['round']!=n or c.get('usage') is not None or c.get('substantive_answer_received') is True or c.get('provider_invocation_committed') is not True or c.get('http_request_started') is not True or c.get('network_dispatch')!='response_received' or w.get('terminal_completed') is not False or not _route(c) or e.get('error')!=c.get('transport_error')):return None
  requests=sorted((p/'requests').glob('*.json'));current=p/'requests'/f'{u}.json'
  if not requests or current not in requests or read(current)!=c:return None
  # Prior retries must themselves be terminal, answer-free HTTP failures.
  # An unknown, completed, or partially returned attempt blocks this route.
  if any(not _empty_http(read(x),n) for x in requests if x!=current):return None
  route=p/'dispatch_targets'/f'{u}.json';target=c['request_target']
  if read(route)!=target or _terminal_bind(route)['sha256']!=c['request_target_sha256']:return None
  for k,h in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
   if _terminal_bind(p/k)['sha256']!=c[h]:return None
  raw=e.get('raw_response');raw=json.loads(raw) if isinstance(raw,str) else raw
  if not isinstance(raw,dict):return None
  stream=None;name=None
  if _empty_http(c,n):
   if (p/'stream_events.json').exists() or set(raw)!={'error'} or not _timeout(raw.get('error')):return None
   kind='http_first_output_timeout';provider_code=raw['error']['code']
  elif c.get('status')=='invalid_response' and c.get('transport_error')=='Responses stream reported response.failed':
   sha=c.get('stream_events_sha256')
   if not isinstance(sha,str) or len(sha)!=64:return None
   stream=p/'stream_events.json'
   if not stream.is_file():
    if not allow_archived:return None
    stream=p/'transport'/f'provider_terminal_{sha}_stream_events.json'
   if _terminal_bind(stream)['sha256']!=sha:return None
   es=read(stream)
   if not isinstance(es,list) or len(es)!=w.get('events') or raw.get('incomplete_stream_events')!=es or not es:return None
   final=es[-1];end=final.get('response') or {}
   if final.get('type')!='response.failed' or end.get('status')!='failed' or end.get('output') not in (None,[]) or end.get('usage') is not None:return None
   failure=end.get('error') or {}
   queued_failure=failure=={'code':'upstream_error','message':'Upstream service temporarily unavailable'}
   read_failure=failure=={'code':'upstream_stream_read_error','message':'Upstream response stream was interrupted','type':'upstream_error'}
   # The terminal event and the ledger already bind this response. Provider
   # queue and empty audio completion events carry no generated answer.
   # A read failure is eligible only before any output item was emitted.
   if queued_failure or read_failure:
    from .retained_sse import canonical_response_events
    canonical=canonical_response_events(es)
    types=[event.get('type') for event in canonical]
    sequence=[event.get('sequence_number') for event in canonical]
    if queued_failure:
     valid=types==['response.created','response.queued','response.audio.done','response.failed'] and set(canonical[2])=={'type','sequence_number'}
    else:
     valid=types==['response.created','response.failed'] and end.get('output')==[]
    values=[event.get('response') or {} for event in canonical if event.get('type')!='response.audio.done']
    if (not valid or sequence!=list(range(len(canonical)))
        or not all(v.get('id')==end.get('id') and v.get('id') and v.get('model')==target['model'] and not v.get('output') and v.get('usage') is None for v in values)
        or any(v.get('status') not in ('queued','in_progress') for v in values[:-1])):return None
    kind='sse_answer_free_upstream_failure';provider_code=failure['code']
   elif end.get('output')!=[]:return None
   elif len(es)==1 and final.get('sequence_number')==0 and _timeout(end.get('error')):
    kind='sse_first_output_timeout';provider_code=end['error']['code']
   elif len(es)==2 and final.get('sequence_number')==0 and es[0]=={'error':{'message':'Too many pending requests, please retry later','type':'rate_limit_error','param':'','code':'gateway_queue_full'}} and (end.get('error') or {}).get('code')=='bad_response_body':
    kind='sse_gateway_queue_full';provider_code='gateway_queue_full'
   elif (c.get('stage')=='reference.native_operation' and len(requests)==1
         and end.get('error',{}).get('code')=='server_is_overloaded'
         and end['error'].get('type')=='service_unavailable_error'
         and end['error'].get('status_code')==500):
    from .retained_sse import canonical_response_events
    canonical=canonical_response_events(es)
    types=[event.get('type') for event in canonical]
    values=[event.get('response') or {} for event in canonical if event.get('type')!='response.metadata']
    role=p/'RESPONSES_EVENT.json'
    if (types!=['response.created','response.in_progress','response.metadata','response.failed']
          or [event.get('sequence_number') for event in canonical]!=list(range(4))
          or not all(value.get('id') and value['id']==end.get('id')
                     and value.get('output')==[] and value.get('usage') is None for value in values)
          or not role.is_file() or digest(role)!=target.get('role_event_sha256')):return None
    kind='sse_server_overloaded';provider_code='server_is_overloaded'
   else:return None
  else:return None
  names=['call.json','error.json','input.json','prompt.txt','schema.json','api_schema.json',f'dispatch_targets/{u}.json']
  hashes={x:_terminal_bind(p/x)['sha256'] for x in names}
  hashes.update({str(x.relative_to(p)):_terminal_bind(x)['sha256'] for x in requests})
  if stream is not None:hashes['stream_events.json']=_terminal_bind(stream)['sha256']
  return dict(kind=kind,provider_code=provider_code,round=n,request_uid=u,evidence_sha256=hashes)
 except (OSError,ValueError,KeyError,TypeError,AttributeError):return None


def retryable_terminal_receipt(round_dir, round_index):
    """Verify a final, explicitly retryable transient on the same service.
    Never treat ambiguous streams, model refusals, or account errors as retry.
    """
    if exact := _explicit_transient_before_answer(Path(round_dir)/'model',round_index):
        model=Path(round_dir)/'model'
        return dict(call_sha256=digest(model/'call.json'),request_uid=exact['request_uid'],
                    request_ledgers_sha256={p.name:digest(p) for p in sorted((model/'requests').glob('*.json'))},
                    terminal_provider_failure=dict(kind='explicit_transient_before_answer',proof=exact))
    import time
    model=Path(round_dir)/'model'
    if (round_dir/'program').exists() or any((model/n).exists() for n in
        ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json',
         'response_retention.json','RECEIVED_IMAGES.json')):
        return None
    try:
        c=read(model/'call.json'); target=c['request_target']; wire=c['transport']; uid=c['request_uid']
        if (c.get('round')!=round_index or c.get('usage') is not None or c.get('substantive_answer_received') is True
                or c.get('provider_invocation_committed') is not True or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='response_received' or wire.get('terminal_completed') is not False
                or target.get('provider')!='gateway' or target.get('model') not in ('model-prior','model-current') or target.get('account_id')!='gateway_profile'):
            return None
        reqs=sorted((model/'requests').glob('*.json'))
        if len(reqs)!=1 or read(reqs[0])!=c:return None
        route=model/'dispatch_targets'/f'{uid}.json'
        if read(route)!=target or digest(route)!=c['request_target_sha256']:return None
        for n,f in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
            if digest(model/n)!=c[f]:return None
        err=read(model/'error.json')
        if err.get('error')!=c.get('transport_error'):return None
        ep=model/'stream_events.json'
        if c.get('status')=='transport_failed' and c.get('http_status')==503 and c.get('transport_error')=='Astra HTTP error 503':
            body=json.loads(err.get('raw_response') or '{}');e=body.get('error') or {}
            if (wire.get('events')!=0 or wire.get('wire_bytes')!=0 or ep.exists() or c.get('stream_events_sha256')
                    or e.get('code')!='model_not_found' or f"No available channel for model {target['model']}" not in e.get('message','')):
                return None
            term=dict(kind='terminal_model_channel_temporarily_unavailable',http=503)
        elif c.get('status')=='invalid_response' and c.get('transport_error')=='Responses stream reported response.failed':
            events=read(ep)
            if not events or digest(ep)!=c.get('stream_events_sha256') or len(events)!=wire['events'] or events[-1].get('type')!='response.failed':return None
            end=events[-1].get('response') or {};e=end.get('error') or {};msg=e.get('message','');code=e.get('code')
            if end.get('status')!='failed' or end.get('output') or end.get('usage') is not None:return None
            if any(z.get('type') in ('response.completed','response.output_text.done','response.function_call_arguments.done')
                    or (z.get('type')=='response.output_item.done' and z.get('item',{}).get('type')!='reasoning') for z in events):return None
            output_types={'response.output_text.delta','response.output_item.added','response.content_part.added','response.reasoning_summary_text.delta','response.reasoning_summary_part.added','response.reasoning_summary_text.done','response.reasoning_summary_part.done','response.output_item.done'}
            neutral={'response.created','response.in_progress','response.failed','response.metadata','keepalive'}
            sideband = len(events)==2 and events[0] in (
                {'error':{'code':None,'message':'Service temporarily unavailable','param':'','type':'api_error'}},
                {'error':{'code':None,'message':'Upstream rate limit exceeded, please retry later','param':'','type':'rate_limit_error'}})
            if any(z.get('type') not in neutral|output_types for z in events) and not sideband:return None
            partial=any(z.get('type') in output_types for z in events)
            if partial:
                if not ((code=='server_error' and 'You can retry your request' in msg)
                        or (code=='upstream_stream_break' and 'safe to retry' in msg.lower())):return None
            else:
                if not (e.get('type')=='rate_limit_error' and 'retry later' in msg.lower()
                        or e.get('type')=='service_unavailable_error' and ('unavailable' in msg.lower() or 'overloaded' in msg.lower())
                        or msg=='Service temporarily unavailable'
                        or (e=={'message':'upstream stream ended before terminal event','type':'bad_response_body','param':'','code':'bad_response_body'}
                            and end.get('output')==[] and (len(events)==1 or sideband) and events[-1].get('sequence_number')==0
                            and (err.get('raw_response') or {}).get('incomplete_stream_events')==events)
                        or (e=={'code':'upstream_error','message':'Upstream service temporarily unavailable'}
                            and end.get('output')==[] and end.get('model')==target['model']
                            and [x.get('type') for x in events]==['keepalive','response.failed']
                            and set(events[0])<= {'type','sequence_number'})):return None
            wait=(e.get('headers') or {}).get('retry-after')
            if wait is not None and (not str(wait).isdigit() or time.time()<ep.stat().st_mtime+int(wait)):return None
            term=dict(kind='explicit_provider_failed_retryable',events_sha256=digest(ep),partial_unexecuted=partial,code=code)
        else:return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
                    request_ledgers_sha256={p.name:digest(p) for p in reqs},
                    terminal_provider_failure=term)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return None



def verified_explicit_partial_transport_receipt(round_dir,round_index):
    """Only exact approved HTTP2/read transport failure; incomplete output stays inert."""
    from .retained_partial_gateway import verify_native_partial_final
    model=Path(round_dir)/'model'
    if (round_dir/'program').exists() or any((model/n).exists() for n in
            ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json',
             'response_retention.json','RECEIVED_IMAGES.json')):
        return None
    try:
        c=read(model/'call.json');target=c['request_target'];wire=c['transport'];uid=c['request_uid']
        if (c.get('round')!=round_index or c.get('status')!='invalid_response'
                or c.get('usage') is not None or c.get('substantive_answer_received') is True
                or c.get('provider_invocation_committed') is not True
                or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='response_received'
                or wire.get('terminal_completed') is not False
                or target.get('account_id')!='gateway_profile' or target.get('provider')!='gateway'
                or target.get('model') not in ('model-prior','model-current')):
            return None
        requests=sorted((model/'requests').glob('*.json'))
        if len(requests)!=1 or requests[0].name!=uid+'.json' or read(requests[0])!=c:
            return None
        events=read(model/'stream_events.json')
        if not events:return None
        last=events[-1]
        http2=(c.get('transport_error')=='Responses stream ended without response.completed'
               and wire.get('interruption_type')=='upstream_http2_stream_error'
               and last==dict(type='error',sequence_number=0,code='upstream_http2_stream_error',
                              message='Upstream HTTP/2 stream failed',param=None))
        read_error=(c.get('transport_error')=='Responses stream reported error'
               and last==dict(type='error',sequence_number=0,code='upstream_stream_read_error',
                              message='Upstream response stream was interrupted',param=None))
        if not (http2 or read_error):return None
        if any(e.get('type') in ('response.failed','response.completed','response.incomplete')
               or 'refusal' in str(e.get('type','')).lower()
               or (e.get('item') or {}).get('type')=='refusal'
               or (e.get('part') or {}).get('type')=='refusal' for e in events[:-1]):
            return None
        proof=verify_native_partial_final(model)
        if not proof or proof.get('fragment_kind') not in (
               'unsealed_final_http2_stream_error','unsealed_final_upstream_read_error',
               'opaque_item_without_public_answer'):
            return None
        if proof.get('fragment_kind')=='opaque_item_without_public_answer' and proof.get('incomplete_text_bytes')!=0:
            return None
        if any(proof.get(k) is not False for k in ('output_item_complete','completed_response',
                'tool_items_executed','original_request_replayed')) or proof.get('event_text_matches_all_deltas') is not True:
            return None
        if proof.get('request_uid')!=uid:return None
        # Normalize paths so the same proof must revalidate after the exact
        # failed round is archived by the existing epoch controller.
        proof['evidence_sha256']={str(Path(f).relative_to(model)):v for f,v in proof['evidence_sha256'].items()}
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
                    request_ledgers_sha256={p.name:digest(p) for p in requests},
                    explicit_partial_transport=proof)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return None


def locally_closed_sse_receipt(round_dir, round_index):
    """A closed local stream with no final item and no executable program."""
    folder = Path(round_dir)
    model = folder/'model'
    if (folder/'program').exists() or any((model/name).exists() for name in
            ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json',
             'RECEIVED_IMAGES.json','response_retention.json')):
        return None
    try:
        call = read(model/'call.json')
        wire = call['transport']
        uid = call['request_uid']
        error = read(model/'error.json')
        ended = 'Responses stream ended without response.completed'
        # Explicit upstream disconnect also closes an uncommitted local stream.
        if call.get('transport_error')=='Responses stream reported error':
            ev=read(model/'stream_events.json')
            if not ev or ev[-1].get('type')!='error' or ev[-1].get('code') not in ('upstream_stream_read_error','stream_timeout'):return None
            ended=call['transport_error']
        overloaded=call.get('transport_error')=='Responses stream reported response.failed'
        if overloaded:ended=call['transport_error']
        if (call['round'] != round_index or call['status'] != 'invalid_response'
                or call.get('transport_error') != ended or error.get('error') != ended
                or call.get('usage') is not None or call.get('substantive_answer_received') is True
                or call.get('provider_invocation_committed') is not True
                or call.get('http_request_started') is not True
                or call.get('network_dispatch') != 'response_received' or not _route(call)
                or wire.get('terminal_completed') is not False
                or wire.get('interruption_type') not in (None, 'TimeoutError', 'upstream_http2_stream_error')):
            return None
        csv = model/'stream_events.json'
        wire_sha = digest(csv)
        events = read(csv)
        body = error['raw_response']
        body = json.loads(body) if isinstance(body, str) else body
        if (wire_sha != call.get('stream_events_sha256') or not events
                or body.get('incomplete_stream_events') != events or len(events) != wire.get('events')):
            return None
        # An item.done with a completed final assistant response belongs to
        # the retained-answer route, even if its wire later closes.
        # A queue preamble has no content. Only accept the exact empty queue before a new
        # in-progress stream closed by the explicit HTTP/2 failure. Never run its deltas.
        if ([x.get('type') for x in events[:5]]==['response.created','response.queued','response.audio.done',
                'response.created','response.in_progress'] and events[-1]==dict(type='error',sequence_number=3,
                code='upstream_http2_stream_error',message='Upstream HTTP/2 stream failed',param=None)):
            if events[2]!=dict(type='response.audio.done',sequence_number=2):return None
            if any(x.get('sequence_number')!=i for i,x in enumerate(events[:-1])):return None
            for i in (0,1,3,4):
                x=events[i].get('response') or {}
                if (x.get('status')!=('queued' if i<2 else 'in_progress') or x.get('output')!=[]
                    or x.get('usage') is not None or x.get('error') or x.get('model')!=call.get('model')):return None
            events=events[3:]
        opened = False
        delta = False
        for i,item in enumerate(events):
            if item.get('type')=='error' and i!=len(events)-1:return None
            if 'refusal' in str(item.get('type','')).lower() or (item.get('part') or {}).get('type')=='refusal':return None
            kind = item.get('type')
            if kind in ('response.metadata', 'keepalive', 'codex.rate_limits',
                        'codex.response.metadata', 'responsesapi.websocket_timing'):
                continue
            if kind in ('response.created', 'response.in_progress'):
                opened = True
                if (item.get('response') or {}).get('output'):
                    return None
                continue
            if kind=='response.failed' and overloaded and i==len(events)-1:
                response=item.get('response') or {}
                reason=response.get('error') or {}
                headers=reason.get('headers') or {}
                wait=headers.get('retry-after','')
                if (response.get('status')!='failed' or response.get('usage') is not None or response.get('output') not in (None,[])
                        or reason.get('type')!='service_unavailable_error' or reason.get('code')!='server_error'
                        or reason.get('status_code')!=500 or reason.get('message')!='Our servers are currently overloaded. Please try again later.'
                        or not str(wait).isdigit() or str(headers.get('retry-after-ms'))!=str(int(wait)*1000)
                        or __import__('time').time()<csv.stat().st_mtime+int(wait)):return None
                continue
            if kind in ('response.completed','response.failed','response.incomplete','response.error'):
                return None
            if kind in ('response.output_item.added','response.output_item.done'):
                output_item = item.get('item') or {}
                if output_item.get('type') not in ('reasoning','message'):
                    return None
                if kind == 'response.output_item.done' and output_item.get('type') == 'message':
                    return None
                delta = True
                continue
            if kind == 'error' and (item.get('code') in ('upstream_http2_stream_error','upstream_stream_read_error','stream_timeout')):
                continue
            if isinstance(kind,str) and kind.startswith(('response.reasoning_', 'response.output_text.', 'response.content_part.')):
                delta = True
                continue
            return None
        if overloaded and events[-1].get('type')!='response.failed':return None
        if not opened or not delta:
            return None
        attempts = sorted((model/'requests').glob('*.json'))
        if not attempts or read(model/'requests'/f'{uid}.json') != call:
            return None
        if any(x.name!=f'{uid}.json' and not _empty_http(read(x), round_index) for x in attempts):
            return None
        route = model/'dispatch_targets'/f'{uid}.json'
        if read(route) != call['request_target'] or digest(route) != call['request_target_sha256']:
            return None
        for artifact, field in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),
                                ('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
            if digest(model/artifact) != call[field]:
                return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
                    request_ledgers_sha256={p.name:digest(p) for p in attempts},
                    terminal_provider_failure=dict(kind='locally_closed_sse_without_commit',wire_sha256=wire_sha,
                                                   error_sha256=digest(model/'error.json')))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None



def verified_closed_final_epoch_receipt(round_dir, round_index):
    """A sealed, schema-valid original answer is not an unanswered retry."""
    import jsonschema
    from .retained_sse import recover_final_sse_item
    model=Path(round_dir)/'model'
    if (Path(round_dir)/'program').exists() or any((model/n).exists() for n in
            ('decision.json','response.json','raw_response.txt',
             'response_retention.json','RECEIVED_IMAGES.json')):
        return None
    try:
        c=read(model/'call.json');target=c['request_target'];uid=c['request_uid']
        if (c.get('stage')!='reference.native_operation' or c.get('round')!=round_index
                or c.get('status')!='invalid_response' or c.get('usage') is not None
                or c.get('provider_invocation_committed') is not True
                or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='response_received'
                or c.get('transport',{}).get('terminal_completed') is not False
                or target.get('account_id')!='gateway_profile' or target.get('provider')!='gateway'
                or target.get('model') not in ('model-prior','model-current')):
            return None
        requests=sorted((model/'requests').glob('*.json'))
        if len(requests)!=1 or requests[0].name!=uid+'.json' or read(requests[0])!=c:
            return None
        events=read(model/'stream_events.json')
        if c['transport'].get('events')!=len(events):return None
        attachments=read(model/'ATTACHED_IMAGES.json')
        images=[dict(handle=r['record']['image_handle'],sha256=r['record']['image_sha256'])
                for r in attachments['images']]
        if (attachments.get('model_input_sha256')!=c['input_sha256'] or images!=c['evidence_images']
                or [r['sha256'] for r in images]!=c['dispatched_image_sha256']
                or read(model/'dispatch_targets'/f'{uid}.json')!=target):
            return None
        _,proof=recover_final_sse_item(model,c)
        if proof.get('no_new_request') is not True:return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,
                    request_ledgers_sha256={p.name:digest(p) for p in requests},
                    sealed_final_transport=proof,attachment_sha256=digest(model/'ATTACHED_IMAGES.json'))
    except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError,jsonschema.ValidationError):
        return None


def validate_closed_epoch_environment(root, boundary, proposed):
    """A paid original program must run only with its original tool contract."""
    if not (boundary.get('empty_tls') or {}).get('sealed_final_transport'):
        return
    from .session import implementation_files,implementation_identity
    prior=read(root/'PACKAGE_SOURCE.json')
    original=Path(prior['path']).resolve(strict=True)
    if (prior['sha256']!=read(root/'SESSION_POLICY.json')['package_source_sha256']
            or implementation_identity(original)!=prior['sha256']):
        raise ValueError('The sealed answer has no exact original source package')
    old=implementation_files(original);new=implementation_files()
    changed={p for p in old.keys()|new.keys() if old.get(p)!=new.get(p)}
    if not changed <= {'rua/retained_sse.py','rua/retained_partial_gateway.py',
                       'rua/native_runtime_epoch.py','rua/session.py'}:
        raise ValueError('A sealed original answer requires its original scientific implementation')
    if proposed!=read(root/'TOOLS.json'):
        raise ValueError('A sealed original answer requires its exact original callable catalogue')


def restore_closed_epoch_round(root, boundary_ref, boundary):
    """Restore original request from the supervisor-owned archive, never redraw."""
    import shutil,tempfile
    proof=(boundary.get('empty_tls') or {}).get('sealed_final_transport')
    if not proof:raise ValueError('No sealed response to restore')
    index=boundary['round'];target=root/f'round_{index:03d}'
    archive=Path(boundary_ref['path']).resolve().parent/'before'/'empty_tls_round'
    if target.exists() or verified_closed_final_epoch_receipt(archive,index)!=boundary['empty_tls']:
        raise ValueError('The exact original sealed round was not uniquely archived')
    # No program exists at this point. Copy, don't consume, original wire.
    with tempfile.TemporaryDirectory(prefix='.sealed-round-',dir=root) as tmp:
        staged=Path(tmp)/target.name
        shutil.copytree(archive,staged,symlinks=True)
        if verified_closed_final_epoch_receipt(staged,index)!=boundary['empty_tls']:
            raise ValueError('The archived original sealed round changed')
        model=staged/'model'
        if read(model/'input.json')['tools']!=read(root/'TOOLS.json'):
            raise ValueError('The original model request used a different callable catalogue')
        write(model/'RETAINED_FINAL_SSE_ITEM.json',proof)
        decision=decision_call.audit_provenance(model,read(model/'call.json'))
        if target.exists():raise ValueError('An original program or request already started')
        staged.rename(target)
    return decision


def verified_output_limit_receipt(round_dir, round_index):
    """Keep a provider-truncated final as inert evidence, never as an executable decision."""
    from .retained_output_limit import output_limit_fragment
    m = Path(round_dir) / 'model'
    try:
        call = read(m/'call.json')
        target = call['request_target']
        uid = call['request_uid']
        if (call.get('round') != round_index or call.get('http_request_started') is not True
                or call.get('substantive_answer_received') is True or call.get('http_status') not in (None,200)
                or target.get('account_id') != 'gateway_profile' or target.get('provider') != 'gateway'
                or target.get('model') not in ('model-prior','model-current') or len(uid) != 32 or not uid.isalnum()
                or call['transport'].get('terminal_completed') is not False
                or any((m/k).exists() for k in ('RECEIVED_IMAGES.json','RETAINED_FINAL_SSE_ITEM.json'))
                or list((m/'requests').glob('*.json')) != [m/'requests'/(uid+'.json')]
                or list((m/'dispatch_targets').glob('*.json')) != [m/'dispatch_targets'/(uid+'.json')]
                or read(m/'dispatch_targets'/(uid+'.json')) != target):
            return None
        fragment = output_limit_fragment(m)
        events = read(m/'stream_events.json')
        end = events[-1]['response']
        items = end['output']
        message = items[-1]
        allowed = {'response.created','response.in_progress','response.metadata',
                   'response.output_item.added','response.output_item.done','response.content_part.added',
                   'response.content_part.done','response.output_text.delta','response.output_text.done'}
        if (not end['usage'] or call.get('usage') != end['usage'] or len(events) != call['transport']['events']
                or any(e['type'] not in allowed for e in events[:-1])
                or any(i['type'] != 'reasoning' for i in items[:-1])
                or [e['item'] for e in events if e['type']=='response.output_item.done'] != items
                or [(e['item']['type'],e['item']['id']) for e in events if e['type']=='response.output_item.added'] != [(i['type'],i['id']) for i in items]
                or any(e.get('item_id') != message['id'] or e.get('content_index') != 0
                       or e.get('output_index') != len(items)-1 for e in events
                       if e['type'].startswith(('response.output_text.', 'response.content_part.')))
                or [e['part'] for e in events if e['type']=='response.content_part.done'] != message['content']
                or any(e['part']['type']!='output_text' for e in events if e['type']=='response.content_part.added')):
            return None
        # Deliberately omit the fragment and all its contents from the execution path.
        details = {k:fragment[k] for k in ('request_uid','response_id','stream_sha256','final_text_sha256')}
        details.update(fragment_kind='provider_output_limit_unexecuted', completed_response=False,
                       output_item_complete=False,tool_items_executed=False,original_request_replayed=False,
                       incomplete_text_bytes=len(fragment['incomplete_output_text'].encode()),
                       evidence_sha256={k:digest(m/k) for k in ('stream_events.json','error.json',
                             'dispatch_target.json','dispatch_targets/'+uid+'.json')})
        return dict(call_sha256=digest(m/'call.json'),request_uid=uid,
                    request_ledgers_sha256={uid+'.json':digest(m/'requests'/(uid+'.json'))},
                    explicit_partial_transport=details)
    except (KeyError,IndexError,TypeError,ValueError,AttributeError,OSError):
        return None



def completed_program_receipt(round_dir, round_index, *, history_root=None):
    """The original executed program and its result can be committed exactly once."""
    from .completed_program_recovery import read_completed_program
    from .image_delivery import verify_received_images
    folder=Path(round_dir);model=folder/'model'
    try:
        output=folder/'program/RESULT.json'
        if not output.is_file():return None
        call=read(model/'call.json');uid=call['request_uid'];target=call['request_target']
        if (call['round']!=round_index or call['stage']!='reference.native_operation'
                or call['status']!='complete' and not (model/'RETAINED_FINAL_SSE_ITEM.json').is_file()
                or (target.get('account_id'),target.get('provider')) not in (
                    ('gateway_profile','gateway'),('alternate_profile','alternate'))
                    and target.get('provider')!='nvidia'):
            return None
        proposal=decision_call.audit_provenance(model,call,retained_history_root=history_root)
        verify_received_images(model/'RECEIVED_IMAGES.json')
        result=read_completed_program(folder/'program',proposal)
        return dict(request_uid=uid,call_sha256=digest(model/'call.json'),
                    request_ledgers_sha256={p.name:digest(p) for p in (model/'requests').glob('*.json')},
                    completed_program_result=dict(result_sha256=digest(output),
                       trace_sha256=digest(folder/'program/TOOL_TRACE.json'),
                       program_sha256=result['program_sha256'],
                       received_images_sha256=digest(model/'RECEIVED_IMAGES.json')))
    except (OSError,ValueError,KeyError,TypeError,AssertionError,AttributeError):return None


def restore_completed_epoch_round(root,boundary_ref,boundary):
    import shutil,tempfile
    from .completed_program_recovery import read_completed_program
    index=boundary['round'];target=root/f'round_{index:03d}'
    archive=Path(boundary_ref['path']).resolve().parent/'before'/'empty_tls_round'
    if target.exists() or completed_program_receipt(archive,index,history_root=root)!=boundary['empty_tls']:
        raise ValueError('Original executed program archive changed')
    with tempfile.TemporaryDirectory(prefix='.completed-round-',dir=root) as tmp:
        staged=Path(tmp)/target.name
        shutil.copytree(archive,staged,symlinks=True)
        if completed_program_receipt(staged,index,history_root=root)!=boundary['empty_tls']:
            raise ValueError('Original executed program copy changed')
        model=staged/'model'
        decision=decision_call.audit_provenance(model,read(model/'call.json'),retained_history_root=root)
        execution=read_completed_program(staged/'program',decision)
        if target.exists():raise ValueError('Original program already registered or executing')
        staged.rename(target)
    return decision,execution


def broken_final_receipt(round_dir, round_index):
    """Prove a terminal but unusable gateway envelope. Never return partial text."""
    import hashlib
    rd=Path(round_dir)
    m=rd/'model'
    try:
        if round_index<1 or (rd/'program').exists() or any((m/f).exists() for f in (
                'decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json')):
            return None
        c=read(m/'call.json')
        target=c['request_target']
        uid=c['request_uid']
        if (c['round']!=round_index or c['stage']!='reference.native_operation'
                or c['status']!='invalid_response' or c['transport_error']!='Invalid final answer content'
                or c.get('http_status') not in (None,200) or c.get('http_request_started') is not True
                or c['transport'].get('terminal_completed') is not False or c.get('substantive_answer_received')
                or len(uid)!=32 or not uid.isalnum() or target['account_id']!='gateway_profile'
                or target['provider']!='gateway' or target['model'] not in ('model-prior','model-current')
                or read(m/'dispatch_target.json')!=target
                or c['request_target_sha256']!=digest(m/'dispatch_target.json')):
            return None
        for sub,record in [('requests',c),('dispatch_targets',target)]:
            f=m/sub/(uid+'.json')
            if list((m/sub).glob('*.json'))!=[f] or read(f)!=record:
                return None
        for f in ('input.json','schema.json','api_schema.json','prompt.txt','stream_events.json'):
            if digest(m/f)!=c[Path(f).stem+'_sha256']:
                return None
        ev=read(m/'stream_events.json')
        error=read(m/'error.json')
        if (error['error']!=c['transport_error'] or not ev or ev[-1]['type']!='response.completed'
                or ev[-1]['response']!=error['raw_response']):
            return None
        response=ev[-1]['response']
        rid=response['id']
        if (not rid or response['status']!='completed' or response.get('incomplete_details')
                or response.get('error') or response['model']!=target['model']
                or len(response['output'])!=2 or ev[0]['response']['id']!=rid or ev[1]['response']['id']!=rid):
            return None
        # Exact single reasoning item and single open message. Gaps alone do not prove loss.
        if [v['type'] for v in ev[:10]]!=[
                'response.created','response.in_progress','response.output_item.added',
                'response.reasoning_summary_part.added','response.reasoning_summary_text.delta',
                'response.reasoning_summary_text.done','response.reasoning_summary_part.done',
                'response.output_item.done','response.output_item.added','response.content_part.added']:
            return None
        if not all(type(v['sequence_number']) is int for v in ev) or any(
                b['sequence_number']<=a['sequence_number'] for a,b in zip(ev,ev[1:])):
            return None
        reasoning,msg=response['output']
        if (reasoning['type']!='reasoning' or ev[7]['item']!=reasoning
                or ev[2]['item']['id']!=reasoning['id'] or msg!=ev[8]['item']
                or msg['type']!='message' or msg['role']!='assistant' or msg['phase']!='final_answer'
                or msg['content']!=[] or msg['status']!='in_progress'
                or ev[9]['part']['type']!='output_text' or ev[9]['part']['text']!=''):
            return None
        if (not ev[10:-1] or any(v['type']!='response.output_text.delta' for v in ev[10:-1])
                or any(v['item_id']!=msg['id'] or v['content_index']!=0 or v['output_index']!=1 for v in ev[9:-1])):
            return None
        text=''.join(v['delta'] for v in ev[10:-1])
        if not text.lstrip().startswith('{'):
            return None
        try:
            json.loads(text)
            return None
        except json.JSONDecodeError as ex:
            if not ex.msg.startswith('Unterminated string'):
                return None
        fragment=dict(request_uid=uid,response_id=rid,stream_sha256=c['stream_events_sha256'],
            final_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            fragment_kind='open_final_in_terminal_envelope',completed_response=True,
            output_item_complete=False,tool_items_executed=False,original_request_replayed=False,
            incomplete_text_bytes=len(text.encode()),evidence_sha256={f:digest(m/f) for f in
                ('stream_events.json','error.json','dispatch_target.json','dispatch_targets/'+uid+'.json')})
        return dict(call_sha256=digest(m/'call.json'),request_uid=uid,
                    request_ledgers_sha256={uid+'.json':digest(m/'requests'/(uid+'.json'))},
                    explicit_partial_transport=fragment)
    except (KeyError,IndexError,TypeError,ValueError,AttributeError,OSError):
        return None

def zero_byte_closed_stream_receipt(round_dir, round_index):
    # Explicit local stream closure before even a single returned byte. The
    # provider may have received the request; the original decision was never
    # received or executed. Preserve its terminal ledger and retry only it.
    folder=Path(round_dir);model=folder/'model'
    if (folder/'program').exists() or any((model/name).exists() for name in
            ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json','stream_events.json')):
        return None
    try:
        c=read(model/'call.json');target=c['request_target'];uid=c['request_uid'];wire=c['transport']
        if (c.get('round')!=round_index or c.get('stage')!='reference.native_operation'
                or c.get('status')!='invalid_response' or c.get('transport_error')!='Responses stream ended without response.completed'
                or c.get('provider_invocation_committed') is not True or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='unknown_until_response' or c.get('usage') is not None
                or c.get('substantive_answer_received') or c.get('stream_events_sha256')
                or wire.get('events')!=0 or wire.get('wire_bytes')!=0 or wire.get('terminal_completed') is not False
                or target.get('provider')!='gateway' or target.get('account_id')!='gateway_profile'
                or target.get('model') not in ('model-prior','model-current')):
            return None
        req=model/'requests'/f'{uid}.json';route=model/'dispatch_targets'/f'{uid}.json'
        if list((model/'requests').glob('*.json'))!=[req] or read(req)!=c or read(route)!=target or digest(route)!=c['request_target_sha256']:return None
        if any(digest(model/name)!=c[field] for name,field in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256'))):return None
        error=read(model/'error.json')
        if error!={'error':'Responses stream ended without response.completed','raw_response':None}:return None
        return dict(call_sha256=digest(model/'call.json'),request_uid=uid,request_ledgers_sha256={req.name:digest(req)},
            terminal_provider_failure=dict(kind='explicit_provider_failed_retryable',code='closed_stream_without_bytes',error_sha256=digest(model/'error.json')))
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return None


def empty_tls_receipt(round_dir, round_index):
    """A real network failure with no model output or open request; keep the full directory."""
    if (Path(round_dir)/'program/RESULT.json').is_file():
        return completed_program_receipt(round_dir,round_index)
    model=round_dir/'model'
    if (round_dir/'program').exists() or not (model/'call.json').is_file():
        return None
    if proof:=zero_byte_closed_stream_receipt(round_dir,round_index):return proof
    if proof:=broken_final_receipt(round_dir,round_index):return proof
    if sealed:=verified_closed_final_epoch_receipt(round_dir,round_index):return sealed
    if partial:=locally_closed_sse_receipt(round_dir,round_index):return partial
    if any((model/name).exists() for name in
           ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json')):
        return None

    call=read(model/'call.json')
    trace=call.get('transport',{})
    if call.get('transport_error')=='Responses stream reported response.incomplete':
        return verified_output_limit_receipt(round_dir,round_index)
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
        return (terminal_provider_failure_receipt(round_dir,round_index) or retryable_terminal_receipt(round_dir,round_index) or provider_tool_mismatch_receipt(round_dir,round_index) or verified_partial_final_epoch_receipt(round_dir,round_index) or verified_explicit_partial_transport_receipt(round_dir,round_index))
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


def cli_failed_original(root, origin, n):
    # A terminal CLI authentication failure can be continued by the original
    # owner on its approved Responses account. Never run a partial answer.
    model=origin/'model'
    call=read(model/'call.json')
    t=call['request_target']
    key=call['request_uid']
    err=read(model/'error.json')
    if (call['round']!=n or call['stage']!='reference.native_operation'
            or call['status']!='codex_cli_failed' or t['provider']!='codex_cli'
            or t['model']!='model-current' or t['protocol']!='codex_exec_stage_thread_v1'
            or call.get('usage') is not None or call.get('substantive_answer_received')
            or err['error']!=call['transport_error'] or err.get('raw_response')
            or not call.get('provider_invocation_committed') or (origin/'program').exists()
            or any((model/k).exists() for k in ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json','response_retention.json','stream_events.json'))):
        raise ValueError('Not an unanswered Codex interruption')
    req=model/'requests'/f'{key}.json'
    if list((model/'requests').glob('*.json'))!=[req] or read(req)!=call:
        raise ValueError('Ambiguous CLI request ledger')
    route=model/'dispatch_targets'/f'{key}.json'
    if read(route)!=t or digest(route)!=call['request_target_sha256']:
        raise ValueError('Wrong original target')
    for k in ('prompt.txt','input.json','schema.json','api_schema.json'):
        if digest(model/k)!=call[k.split('.')[0]+'_sha256']:
            raise ValueError('Changed CLI request '+k)
    i=t['logical_round']
    marker=root/'RUNTIME_EPOCH.json'
    start=read(marker)['first_round'] if marker.exists() else 0
    base=root/(f'ASTRA63_{start:03d}' if marker.exists() else 'ASTRA_THREAD')
    if i<1 or n!=start+i or (base/f'turn_{i+1:03d}').exists():
        raise ValueError('Unexpected thread extent')
    turn=base/f'turn_{i:03d}'
    if {x.name for x in turn.iterdir()}!={'request.json','stdout.jsonl','stderr.log'}:
        raise ValueError('Possible retained answer')
    prev=base/f'turn_{i-1:03d}'
    last=read(prev/'completed.json')
    request=read(turn/'request.json')
    events=[json.loads(line) for line in (turn/'stdout.jsonl').read_text().splitlines()]
    if [x.get('type') for x in events]!=['thread.started','turn.started','error','turn.failed']:
        raise ValueError('Ambiguous CLI completion')
    if ('refresh token was revoked' not in events[-2]['message']
            or events[-1]['error']['message']!=events[-2]['message']
            or request['index']!=i or last['logical_round']!=i-1
            or not t['stage_scope_sha256']==request['scope_sha256']==last['stage_scope_sha256']
            or not request['previous_thread']==last['thread_id']==events[0]['thread_id']
            or last['stdout_sha256']!=digest(prev/'stdout.jsonl')
            or last!=read(root/f'round_{n-1:03d}'/'model/response.json')):
        raise ValueError('CLI thread or prior response changed')
    return dict(request_uid=key,call_sha256=digest(model/'call.json'),cli_auth_terminal={
        'error':digest(model/'error.json'),'turn':digest(turn/'stdout.jsonl'),
        'request':digest(turn/'request.json'),'last':digest(prev/'completed.json')})


def read_boundary(ref, root):
    path = Path(ref['path']).resolve(strict=True)
    if digest(path) != ref['sha256'] or not path.is_relative_to(root.parents[2]):
        raise ValueError('Use the host-authored boundary for this case workspace.')
    boundary = read(path)
    required_cycle = set(CYCLE_FILES)
    if (boundary['round']==0 and boundary.get('model_calls')==1
            and not (root/'RUNTIME_EPOCH.json').exists()
            and (boundary.get('empty_tls') or {}).get('terminal_provider_failure',{}).get('kind')=='explicit_transient_before_answer'
            and not (root.parent/'RECEIVED.json').exists()
            and read(root.parent/'CYCLE_STATE.json')['received'] is None):
        required_cycle.discard('RECEIVED.json')
    if (boundary['schema'] != 'dex-native-runtime-epoch-v1' or boundary['session'] != str(root)
            or set(boundary['session_files']) != set(FILES)
            or set(boundary['cycle_files']) != required_cycle):
        raise ValueError('Runtime epoch has a different scope or missing receipts.')
    for folder, records in ((root,boundary['session_files']), (root.parent,boundary['cycle_files'])):
        if any(digest(folder/name)!=sha for name,sha in records.items()):
            raise ValueError('Original owner, tools, or received evidence changed at the migration boundary.')
    if digest(root.parents[1]/'NATIVE_DYNAMICS_INPUT.json') != boundary['native_input_sha256']:
        raise ValueError('Original native scientific inputs changed.')
    upcoming = root/f"round_{boundary['round']:03d}"
    # A prepared but undispatched directory may still be present during the
    # read-only check. The controller archives it before launching this epoch.
    if correction := boundary.get('rejected_json'):
        archive = path.parent/'before'/'rejected_json_round'
        origin = upcoming if upcoming.is_dir() else archive
        if (archive.exists() and upcoming.exists() or boundary['account']!='gateway_profile'
                or any(boundary.get(k) for k in ('empty_tls','undispatched_stop','restored_workbench',
                    'astra_transfer','historical_unanswered','previous_account'))
                or read(root/'SESSION.json').get('error')!='RuntimeError: Astra returned invalid JSON; no silent fallback'
                or rejected_trace_receipt(origin,boundary['round'])!=correction):
            raise ValueError('Rejected JSON envelope or owner changed')
    elif (empty := boundary.get('empty_tls')) is not None:
        archive = path.parent/'before'/'empty_tls_round'
        origin = upcoming if upcoming.is_dir() else archive
        if 'RECEIVED.json' not in required_cycle and read(origin/'model/ATTACHED_IMAGES.json')['images'] != []:
            raise ValueError('Unexpected first-round attachments')
        if 'cli_auth_terminal' in empty:
            if (boundary.get('account')!='gateway_profile' or boundary.get('astra_transfer')
                    or cli_failed_original(root,origin,boundary['round'])!=empty):
                raise ValueError('Wrong prior CLI turn or requested service')
        elif empty.get('completed_program_result'):
            if completed_program_receipt(origin,boundary['round'],history_root=root)!=empty:
                raise ValueError('The original completed program evidence changed')
        elif empty_tls_receipt(origin,boundary['round']) != empty:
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
    eligible_status = ('running','infrastructure_or_transport_error') if boundary.get('empty_tls') or boundary.get('undispatched_stop') else ('running',)
    if boundary.get('rejected_json'):eligible_status=('infrastructure_or_transport_error',)
    if boundary.get('owner_repair'):
        repair=boundary['owner_repair']
        previous=root/f"round_{round_index-1:03d}"/'program/RESULT.json'
        if (round_index<1 or status['status']!='owner_blocked'
                or (status.get('value') or {}).get('state')!='blocked'
                or repair['session_sha256']!=digest(root/'SESSION.json')
                or repair['previous_sha256']!=digest(previous)
                or repair['dependency']!=status['value']['reason']
                or read(previous)!=status['rounds'][-1]['execution']):
            raise ValueError('The repaired original owner boundary changed.')
        eligible_status=(*eligible_status,'owner_blocked')
    if (status['status'] not in eligible_status or status['stage'] != 'reference.native_operation'
            or (not round_index and not (
                status['status']=='infrastructure_or_transport_error'
                and status['model_calls']==1 and not status['rounds']
                and not (root/'RUNTIME_EPOCH.json').exists()
                and (boundary.get('empty_tls') or {}).get('terminal_provider_failure',{}).get('kind')=='explicit_transient_before_answer'))
            or len(status['rounds']) != round_index
            or status['model_calls'] != boundary['model_calls']):
        raise ValueError('Runtime epoch must start after the last committed original program.')
    if boundary.get('undispatched_stop'):
        previous=read(root/'CODEX_HANDOFF.json')
        index=round_index-previous['first_round']
        last=root/'CODEX_THREAD'/f'turn_{index-1:03d}'
        witness=read(last/'completed.json')
        if (index<1 or status.get('error')!='RuntimeError: Overnight window closed'
            or boundary.get('empty_tls') or (root/'CODEX_THREAD'/f'turn_{index:03d}').exists()
            or previous['model']!='model-secondary' or previous['thread_scope']!=witness['stage_scope_sha256']
            or witness['logical_round']!=index-1 or witness['stdout_sha256']!=digest(last/'stdout.jsonl')
            or witness!=read(root/f'round_{round_index-1:03d}'/'model/response.json')
            or digest(last/'completed.json')!=boundary['undispatched_stop']):
            raise ValueError('Missing verified stop before dispatch')
    prior = read(root/'SESSION_POLICY.json')
    mutable = {'developer_prefix_sha256','package_source_sha256'}
    if (boundary.get('empty_tls') or {}).get('cli_auth_terminal'):
        if prior.get('model_transport') not in ('codex_exec_stage_thread_v1','host_scoped_responses_v1') or policy.get('model_transport')!='host_scoped_responses_v1':
            raise ValueError('Only migrate a verified terminal CLI turn to Responses')
        mutable.add('model_transport')
    # A new epoch may opt into the compact append-only history protocol.
    # No scientific parameters, account, tool authority or budgets change.
    mutable.update(k for k in ('compact_native_history','append_visual_history','compact_repeated_current_context')
                   if policy.get(k) is True and prior.get(k) in (None,False,True))
    if any(prior.get(k)!=policy[k] for k in policy if k not in mutable):
        raise ValueError('The owner stage policy changed outside the runtime epoch.')
    if read(root/'OUTPUT_CONTRACT.json') != output_schema or route['account_id'] != boundary['account']:
        raise ValueError('Use the original output contract and approved account.')
    original_context = read(root/'CONTEXT.json')
    evolving = {'agent_governance','library_guidance','operation_topics','task_experience','reusable_capabilities','workbench_python','offline_metrics_only'}
    from .object_first_policy import strip_metric_feedback
    if ({k:v for k,v in strip_metric_feedback(context).items() if k not in evolving}
            != {k:v for k,v in strip_metric_feedback(original_context).items() if k not in evolving}):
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
    validate_closed_epoch_environment(root,boundary,proposed)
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
    if (boundary.get('empty_tls') or {}).get('sealed_final_transport'):
        if boundary.get('previous_account',boundary['account'])!=boundary['account']:
            raise ValueError('A sealed decision cannot migrate to a different provider account')
        value['sealed_final_transport']=boundary['empty_tls']['sealed_final_transport']
    if boundary.get('previous_account'):
        value.update(previous_account=boundary['previous_account'],account=boundary['account'])
    if boundary.get('rejected_json'):value['rejected_json']=boundary['rejected_json']
    if verify_only:
        return value
    if (root/f"round_{boundary['round']:03d}").exists():
        raise ValueError('The supervisor must archive undispatched preparation before a unique cutover.')
    marker=root/'RUNTIME_EPOCH.json'
    if marker.is_file():
        previous=read(marker)
        same_round=previous['first_round']==boundary['round']
        terminal=(boundary.get('empty_tls') or {}).get('terminal_provider_failure',{})
        if (previous['package_source_sha256']!=prior_package or previous['first_round']>boundary['round']
                or (same_round and not (terminal.get('kind') in ('explicit_transient_before_answer','explicit_provider_failed_retryable','locally_closed_sse_without_commit')
                        or (boundary.get('empty_tls') or {}).get('explicit_partial_transport') or (boundary.get('empty_tls') or {}).get('sealed_final_transport') or (boundary.get('empty_tls') or {}).get('completed_program_result') or boundary.get('rejected_json')))):
            raise ValueError('Wrong preceding runtime epoch identity.')
        # This previous epoch requested an answer but received none. Its
        # original program prefix has not advanced. Preserve the marker
        # alongside the exactly archived failed attempt.
        suffix=f"_{digest(marker)[:16]}" if same_round else ''
        archive=root/f"RUNTIME_EPOCH_{previous['first_round']:03d}{suffix}.json"
        if archive.exists():raise ValueError('Prior epoch already archived; verify existing cutover.')
        marker.rename(archive)
    write(root/'CONTEXT.json',context)
    write(root/'TOOLS.json',proposed)
    write(root/'SESSION_POLICY.json',policy)
    write(root/'PACKAGE_SOURCE.json',dict(path=str(Path(__file__).resolve().parent.parent),sha256=sha))
    write(root/'RUNTIME_EPOCH.json',value)
    return value
