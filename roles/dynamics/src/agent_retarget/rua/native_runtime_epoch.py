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


def _overloaded_commentary_prefix(model, call, error, events):
    """Verify the closed commentary and still-open final under the exact overload envelope."""
    from .retained_commentary import _interrupted_message
    from agent_retarget.astra_client import APPROVED_ROUTES
    target=call['request_target']
    if (call.get('stage')!='reference.native_operation' or call.get('model')!='model-current'
            or not all(x.get('model')==call['model'] and x.get('status')=='in_progress'
                       and x.get('output')==[] and x.get('usage') is None and x.get('error') is None
                       for x in (e.get('response',{}) for e in events[:2]))
            or [e.get('type') for e in events[:2]]!=['response.created','response.in_progress']
            or any(e.get('sequence_number')!=i for i,e in enumerate(events[:-1]))):
        return None
    end=events[-1].get('response') or {}
    rid=events[0]['response'].get('id')
    if (not rid or events[-1].get('type')!='response.failed' or end.get('model')!=call['model']
            or end.get('id')!=rid or events[1]['response'].get('id')!=rid
            or events[-1].get('sequence_number') not in (len(events)-1,len(events))
            or any((e.get('response') or {}).get('id',rid)!=rid or e.get('response_id',rid)!=rid for e in events)):
        return None
    reason=end.get('error') or {}
    headers=reason.get('headers') or {}
    wait=headers.get('retry-after')
    if (reason!={'type':'service_unavailable_error','param':None,'code':'server_error',
                'message':'Our servers are currently overloaded. Please try again later.',
                'headers':headers,'status_code':500}
            or not isinstance(wait,str) or not wait.isdigit() or int(wait)<=0
            or headers!={'retry-after':wait,'retry-after-ms':str(int(wait)*1000)}):
        return None
    prefix=[]
    for e in events[:-1]:
        if e.get('type')=='response.metadata':
            if (set(e)!={'type','sequence_number','response_id','metadata'}
                    or not isinstance(e.get('metadata'),dict)):return None
            continue
        prefix.append(e)
    opened=[(i,e) for i,e in enumerate(prefix) if e.get('type')=='response.output_item.added']
    ids=[e['item'].get('id') for _,e in opened]
    final=[(i,e) for i,e in opened if e['item'].get('type')=='message' and e['item'].get('phase')=='final_answer']
    if len(ids)!=len(set(ids)) or len(final)!=1:return None
    i,item=final[0];index=item['output_index']
    before=prefix[:i];tail=prefix[i:]
    if index!=len(opened)-1 or any(e.get('output_index')!=index for e in tail):return None
    def verify(segment,partial):
        segment=[dict(e,sequence_number=i) for i,e in enumerate(segment)]
        return _interrupted_message(dict(call,transport=dict(call['transport'],events=len(segment))),
            dict(error,error='Responses stream ended without response.completed',
                 raw_response={'incomplete_stream_events':segment}),partial_final=partial)
    commentary=verify(before,False)
    fragment=verify([*prefix[:2],*(dict(e,output_index=0) for e in tail)],True)
    if not commentary or not fragment or not commentary.get('public_commentary_items'):return None
    route=tuple(call[k] for k in ('provider','base_url','model'))
    attachment=read(model/'ATTACHED_IMAGES.json')
    images=[dict(handle=e['record']['image_handle'],sha256=e['record']['image_sha256']) for e in attachment['images']]
    if (route not in APPROVED_ROUTES or route!=tuple(target[k] for k in ('provider','base_url','model'))
            or target['response_mode']!='sse' or read(model/'dispatch_target.json')!=target
            or attachment['model_input_sha256']!=call['input_sha256'] or images!=call['evidence_images']
            or [e['sha256'] for e in images]!=call['dispatched_image_sha256']):
        return None
    return dict(response_id=rid,public_commentary_sha256=commentary['public_commentary_sha256'],
                incomplete_final_sha256=fragment['partial_final_sha256'],incomplete_final_bytes=fragment['incomplete_text_bytes'],
                retry_after_s=int(wait),completed_response=False,tool_items_executed=False)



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
        commentary_proof=None
        if overloaded and any(e.get('type')=='response.output_item.done' and
                (e.get('item') or {}).get('type')=='message' for e in events):
            commentary_proof=_overloaded_commentary_prefix(model,call,error,events)
            if commentary_proof is None:return None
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
                    if not commentary_proof or output_item.get('phase')!='commentary':return None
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
                                                   error_sha256=digest(model/'error.json'),
                                                   **({'verified_public_prefix':commentary_proof} if commentary_proof else {})))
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
    receipt=boundary.get('empty_tls') or {}
    retained=receipt.get('retained_model_decision')
    if not (receipt.get('sealed_final_transport') or retained):
        return
    from .session import implementation_files,implementation_identity
    prior=read(root/'PACKAGE_SOURCE.json')
    original=Path(prior['path']).resolve(strict=True)
    if (prior['sha256']!=read(root/'SESSION_POLICY.json')['package_source_sha256']
            or implementation_identity(original)!=prior['sha256']):
        raise ValueError('The sealed answer has no exact original source package')
    old=implementation_files(original);new=implementation_files()
    changed={p for p in old.keys()|new.keys() if old.get(p)!=new.get(p)}
    if retained and changed:
        raise ValueError('The complete retained decision must use its exact original runtime')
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


def _original_limit_receipt(round_dir, round_index):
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


def retained_model_decision_receipt(round_dir, round_index, *, history_root=None):
    """The original complete, audited model decision has never reached a program."""
    import hashlib
    from .image_delivery import verify_received_images
    folder=Path(round_dir);model=folder/'model'
    try:
        if (folder/'program').exists():return None
        call=read(model/'call.json');uid=call['request_uid'];target=call['request_target']
        if (call.get('round')!=round_index or call.get('stage')!='reference.native_operation'
                or call.get('status')!='complete' or call.get('provider_invocation_committed') is not True
                or call.get('http_request_started') is not True
                or (target.get('account_id'),target.get('provider'),target.get('model'))!=
                   ('gateway_profile','gateway','model-current')
                or not isinstance(uid,str) or len(uid)!=32 or not uid.isalnum()):
            return None
        requests=sorted((model/'requests').glob('*.json'))
        exact=model/'requests'/f'{uid}.json'
        if not requests or exact not in requests or read(exact)!=call:
            return None
        if any(read(x).get('status') in (None,'inflight','complete') for x in requests if x!=exact):
            return None
        proposal=decision_call.audit_provenance(model,call,retained_history_root=history_root)
        attachments=read(model/'ATTACHED_IMAGES.json')
        images=[dict(handle=r['record']['image_handle'],sha256=r['record']['image_sha256']) for r in attachments['images']]
        if (attachments.get('model_input_sha256')!=call['input_sha256'] or images!=call['evidence_images']
                or any(len(r['sha256'])!=64 for r in images)
                or [r['sha256'] for r in images]!=call['dispatched_image_sha256']):
            return None
        received=model/'RECEIVED_IMAGES.json'
        if received.is_file():verify_received_images(received)
        return dict(request_uid=uid,call_sha256=digest(model/'call.json'),
                    request_ledgers_sha256={p.name:digest(p) for p in requests},
                    retained_model_decision=dict(decision_sha256=digest(model/'decision.json'),
                        response_sha256=digest(model/'response.json'),
                        program_sha256=hashlib.sha256(proposal['program'].encode()).hexdigest(),
                        attachment_sha256=digest(model/'ATTACHED_IMAGES.json'),
                        received_images_sha256=digest(received) if received.is_file() else None))
    except (OSError,ValueError,KeyError,TypeError,AssertionError,AttributeError):return None


def restore_retained_model_epoch_round(root,boundary_ref,boundary):
    import shutil,tempfile
    index=boundary['round'];target=root/f'round_{index:03d}'
    archive=Path(boundary_ref['path']).resolve().parent/'before'/'empty_tls_round'
    if target.exists() or retained_model_decision_receipt(archive,index,history_root=root)!=boundary['empty_tls']:
        raise ValueError('Original complete unexecuted decision archive changed')
    with tempfile.TemporaryDirectory(prefix='.retained-model-',dir=root) as tmp:
        staged=Path(tmp)/target.name
        shutil.copytree(archive,staged,symlinks=True)
        if retained_model_decision_receipt(staged,index,history_root=root)!=boundary['empty_tls']:
            raise ValueError('Original complete unexecuted decision copy changed')
        model=staged/'model'
        decision=decision_call.audit_provenance(model,read(model/'call.json'),retained_history_root=root)
        if target.exists():raise ValueError('Original program already registered or executing')
        staged.rename(target)
    return decision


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


def _original_transport_receipt(round_dir, round_index):
    """A real network failure with no model output or open request; keep the full directory."""
    if (Path(round_dir)/'program/RESULT.json').is_file():
        return completed_program_receipt(round_dir,round_index)
    model=round_dir/'model'
    if (round_dir/'program').exists() or not (model/'call.json').is_file():
        return None
    if retained:=retained_model_decision_receipt(round_dir,round_index):return retained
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
    first = request_start_from_record(read(marker)) if marker.is_file() else 0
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
    first_receipt=boundary.get('empty_tls') or {}
    first_retained=(boundary['round']==0
                    and boundary.get('previous_runtime')==boundary.get('target_runtime')
                    and boundary.get('account')=='gateway_profile'
                    and any(first_receipt.get(key) for key in
                            ('retained_model_decision','sealed_final_transport','completed_program_result')))
    if (boundary['round']==0 and not (root.parent/'RECEIVED.json').exists()
            and read(root.parent/'CYCLE_STATE.json')['received'] is None
            and (first_retained or (boundary.get('model_calls')==1
                 and not (root/'RUNTIME_EPOCH.json').exists()
                 and first_receipt.get('terminal_provider_failure',{}).get('kind')=='explicit_transient_before_answer'))):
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
        if 'RECEIVED.json' not in required_cycle and not first_retained and read(origin/'model/ATTACHED_IMAGES.json')['images'] != []:
            raise ValueError('Unexpected first-round attachments')
        if empty.get('parameter_correction') is not None:
            from .parameter_failure import proof_for
            if (boundary['round'] < 1 or (archive.exists() == upcoming.exists()) or origin.is_symlink()
                    or origin.resolve(strict=True) != origin or boundary['previous_runtime']==boundary['target_runtime']
                    or boundary['account']!='gateway_profile' or any(boundary.get(k) for k in
                         ('previous_account','undispatched_stop','owner_repair','astra_transfer','historical_unanswered'))):
                raise ValueError('The failed parameter request requires its unique original owner and account.')
            exact = proof_for(root, boundary['round'], 'reference.native_operation', round_dir=origin)
            expected = dict(request_uid=exact['request_uid'], call_sha256=exact['files']['model/call.json'],
                    parameter_correction=dict(proof=exact, authorization=dict(
                        approved_request_uid=exact['request_uid'], target_runtime=boundary['target_runtime'],
                        required_new_model=exact['new_model'])))
            if empty!=expected:
                raise ValueError('The archived parameter failure or approval no longer matches.')
        elif 'cli_auth_terminal' in empty:
            if (boundary.get('account')!='gateway_profile' or boundary.get('astra_transfer')
                    or cli_failed_original(root,origin,boundary['round'])!=empty):
                raise ValueError('Wrong prior CLI turn or requested service')
        elif empty.get('completed_program_result'):
            if (first_retained and archive.exists() and upcoming.exists()
                    or completed_program_receipt(origin,boundary['round'],history_root=root)!=empty):
                raise ValueError('The original completed program evidence changed')
        elif empty.get('retained_model_decision'):
            if (archive.exists() and upcoming.exists()
                    or boundary.get('previous_account',boundary['account'])!=boundary['account']
                    or boundary['account']!='gateway_profile'
                    or retained_model_decision_receipt(origin,boundary['round'],history_root=root)!=empty):
                raise ValueError('The original complete unexecuted decision evidence changed')
        elif empty.get('sealed_final_transport') and first_retained:
            if (archive.exists() and upcoming.exists()
                    or boundary.get('previous_account',boundary['account'])!=boundary['account']
                    or verified_closed_final_epoch_receipt(origin,boundary['round'])!=empty):
                raise ValueError('The original sealed unexecuted decision evidence changed')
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


def workbench_repair_projection(root, boundary, status):
    """Expose only matching original read locators at an authorized owner restart."""
    repair = (boundary.get('owner_repair') or {}).get('restored_interface')
    if not repair or repair.get('kind') != 'workbench_call_recovery':
        return None
    required = {'kind', 'round', 'call_id', 'call', 'job', 'job_request_sha256',
                'job_result_sha256', 'read_request', 'read_script'}
    if set(repair) != required or type(repair['round']) is not int or not 0 <= repair['round'] < boundary['round']:
        raise ValueError('Invalid repaired workbench call binding')
    number = repair['round']
    result = read(root / f'round_{number:03d}' / 'program/RESULT.json')
    if result != status['rounds'][number]['execution']:
        raise ValueError('Original committed workbench program differs')
    calls = [call for call in result['tool_calls'] if call['call_id'] == repair['call_id']]
    if len(calls) != 1:
        raise ValueError('Original workbench call is not unique')
    call = calls[0]
    feedback = (call.get('feedback') or {}).get('value') or {}
    if (call['name'] != 'run_case_skill' or call['kwargs'] != repair['call']
            or feedback.get('job') != repair['job'] or feedback.get('status') != 'failed'):
        raise ValueError('Original failed workbench call differs')
    from .case_workbench import CaseWorkbench
    workbench = CaseWorkbench(root, lambda: {}, lambda: {}, lambda: [])
    folder = workbench.job(repair['job'])
    if (digest(folder/'REQUEST.json') != repair['job_request_sha256']
            or digest(folder/'RESULT.json') != repair['job_result_sha256']
            or read(folder/'RESULT.json').get('status') != 'failed'):
        raise ValueError('Original failed workbench request or receipt differs')
    request, scripts = workbench.submitted_command_code(repair['job'])
    argv = request['argv']
    if len(argv) < 3 or argv[0] != 'python':
        raise ValueError('Original workbench argument layout differs')
    reads = {}
    for key, path in (('read_request', argv[2]), ('read_script', argv[1])):
        name = path.removeprefix('/code/')
        if not path.startswith('/code/') or name not in scripts:
            raise ValueError('Original workbench source path differs')
        locator = dict(path=path, job=repair['job'], expected_sha256=digest(scripts[name]))
        if repair[key] != locator:
            raise ValueError('Original workbench read locator differs')
        reads[key] = dict(tool='read_case_file', arguments=locator)
    return dict(original_failed_call=dict(tool=call['name'], arguments=call['kwargs']),
                **reads)


def verify_checkpoint(root, boundary, route, context, policy, output_schema, *, resident=None):
    from .sealed_rows import SessionRows, restore
    status = restore(root/'SESSION.json',resident, materialize_on_verification=True) if isinstance(resident,SessionRows) else read(root/'SESSION.json')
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
                and (boundary.get('empty_tls') or {}).get('terminal_provider_failure',{}).get('kind')=='explicit_transient_before_answer'
                or boundary['previous_runtime']==boundary['target_runtime']
                and boundary['account']=='gateway_profile' and not status['rounds']
                and type(status['model_calls']) is int and status['model_calls']>=1
                and any((boundary.get('empty_tls') or {}).get(k) for k in (
                    'retained_model_decision','completed_program_result','sealed_final_transport',
                    'explicit_partial_transport'))))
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
    correction=(boundary.get('empty_tls') or {}).get('parameter_correction')
    if correction is not None and (route.get('provider')!='gateway' or route.get('model')!=correction['proof']['new_model']
            or route.get('model')==correction['proof']['old_model'] or status['status']!='infrastructure_or_transport_error'):
        raise ValueError('The original parameter failure must resume with the approved provider correction.')
    if read(root/'OUTPUT_CONTRACT.json') != output_schema or route['account_id'] != boundary['account']:
        raise ValueError('Use the original output contract and approved account.')
    original_context = read(root/'CONTEXT.json')
    evolving = {'agent_governance','library_guidance','operation_topics','task_experience','reusable_capabilities','workbench_python','offline_metrics_only'}
    from .object_first_policy import strip_metric_feedback
    if ({k:v for k,v in strip_metric_feedback(context).items() if k not in evolving}
            != {k:v for k,v in strip_metric_feedback(original_context).items() if k not in evolving}):
        raise ValueError('The upgraded owner scientific context differs from its original context.')
    from .session_continuation import round_folders
    from .production_epoch import committed_history, audit_committed_row
    records = committed_history(root, boundary.get('committed_history'))
    def verify_round(item):
        number, folder = item
        audit_committed_row(root, number, folder, status['rounds'][number], records)

    with ThreadPoolExecutor(max_workers=6) as workers:
        for _ in workers.map(verify_round, enumerate(round_folders(root, range(round_index)))):
            pass
    cycle = read(root.parent/'CYCLE_STATE.json')
    if cycle['selected']:
        raise ValueError('The original owner already signed the result.')
    return status


def _verified_undispatched_epoch(root, boundary, proposed, policy, sha, accepted_images):
    """A host crash after writing the marker has no side effects to replay."""
    marker = root/'RUNTIME_EPOCH.json'
    current = root/f"round_{boundary['round']:03d}"
    if (marker.is_symlink() or boundary['reenter_epoch'] != {'path':str(marker),'sha256':digest(marker)}
            or boundary['previous_runtime'] != boundary['target_runtime']
            or boundary['round'] < 1 or (root/'SESSION.tail.json').exists()):
        raise ValueError('An unfinished handover must resume in that exact installation')
    previous = read(marker)
    anchor = previous['applied_boundary']
    path = Path(anchor['path']).resolve(strict=True)
    if (not path.is_relative_to(root.parents[2]) or str(path) != anchor['path']
            or path.name != 'BOUNDARY.json' or digest(path) != anchor['sha256']):
        raise ValueError('The applied owner boundary changed')
    original = read(path)
    still_same = ('schema','case','account','session','target_runtime','round','model_calls',
                  'cycle_files','native_input_sha256','committed_history')
    special = ('previous_account','astra_transfer','owner_repair','restored_workbench',
               'empty_tls','undispatched_stop','rejected_json')
    if (any(original.get(k) != boundary.get(k) for k in still_same)
            or original.get('reenter_epoch') or any(b.get(k) for b in (original,boundary) for k in special)
            or previous.get('status')!='applied' or previous['first_round']!=boundary['round']
            or previous['previous_model_calls']!=boundary['model_calls']
            or previous['native_input_sha256']!=boundary['native_input_sha256']
            or previous['cycle_state_sha256']!=boundary['cycle_files']['CYCLE_STATE.json']
            or previous['package_source_sha256']!=sha or previous['received_images']!=accepted_images
            or previous.get('committed_history')!=boundary.get('committed_history')
            or previous['developer_prefix_sha256']!=policy['developer_prefix_sha256']
            or previous['completed_programs_replayed'] is not False):
        raise ValueError('The prior owner, inputs, or dispatch evidence changed')
    receipts=original['session_files']
    if (set(receipts)!=set(FILES)
            or previous['original_session_sha256']!=receipts['SESSION.json']
            or previous['original_tool_table_sha256']!=receipts['TOOLS.json']
            or previous['original_policy_sha256']!=receipts['SESSION_POLICY.json']
            or any(digest(path.parent/'before'/k)!=v for k,v in receipts.items())
            or boundary['session_files']['SESSION.json']!=receipts['SESSION.json']
            or read(root/'SESSION_POLICY.json')!=policy or read(root/'TOOLS.json')!=proposed
            or read(root/'PACKAGE_SOURCE.json')!={'path':str(Path(__file__).resolve().parent.parent),'sha256':sha}):
        raise ValueError('The sealed owner or current executable contract changed')
    if (current.is_symlink() or (current/'program').exists()
            or any((current/'model'/k).exists() for k in ('call.json','decision.json','requests',
                     'raw_response.txt','response.json','RETAINED_FINAL_SSE_ITEM.json'))):
        raise ValueError('The owner already entered a dispatch or program')
    return previous


def first_provider_request(boundary):
    # The boundary follows committed history. A separately authenticated
    # paid decision or completed program still belongs to the previous key.
    saved = boundary.get('empty_tls') or {}
    carried = [name for name in ('completed_program_result','retained_model_decision','sealed_final_transport')
               if saved.get(name)]
    if len(carried)>1:
        raise ValueError('Ambiguous retained owner round')
    return boundary['round'] + bool(carried)


def request_start_from_record(marker):
    index = marker['first_round']
    request = marker.get('first_request_round',index)
    if type(index) is not int or index<0 or type(request) is not int or request not in (index,index+1):
        raise ValueError('Invalid provider request boundary')
    return request


def record_epoch(root, boundary, context, tools, policy, sha, *, accepted_images, verify_only, boundary_ref=None):
    proposed = [tool.public() for tool in tools]
    validate_closed_epoch_environment(root,boundary,proposed)
    command = next(tool for tool in proposed if tool['name']=='run_case_command')
    argv = command['arguments']['properties']['argv']['items']
    prior_package = read(root/'SESSION_POLICY.json')['package_source_sha256']
    value = dict(status='verified_before_dispatch' if verify_only else 'applied',
                 previous_package_source_sha256=prior_package,
                 first_round=boundary['round'], first_request_round=first_provider_request(boundary),
                 previous_model_calls=boundary['model_calls'],
                 original_session_sha256=boundary['session_files']['SESSION.json'],
                 original_policy_sha256=boundary['session_files']['SESSION_POLICY.json'],
                 original_tool_table_sha256=boundary['session_files']['TOOLS.json'],
                 committed_history=boundary.get('committed_history'),
                 native_input_sha256=boundary['native_input_sha256'],
                 cycle_state_sha256=boundary['cycle_files']['CYCLE_STATE.json'],
                 received_images=accepted_images, package_source_sha256=sha,
                 developer_prefix_sha256=policy['developer_prefix_sha256'],
                 command_argument_limits=argv, completed_programs_replayed=False)
    if (boundary.get('empty_tls') or {}).get('sealed_final_transport'):
        if boundary.get('previous_account',boundary['account'])!=boundary['account']:
            raise ValueError('A sealed decision cannot migrate to a different provider account')
        value['sealed_final_transport']=boundary['empty_tls']['sealed_final_transport']
    if (boundary.get('empty_tls') or {}).get('retained_model_decision'):
        if boundary.get('previous_account',boundary['account'])!=boundary['account']:
            raise ValueError('A complete retained decision cannot migrate accounts')
        value['retained_model_decision']=boundary['empty_tls']['retained_model_decision']
    if boundary.get('previous_account'):
        value.update(previous_account=boundary['previous_account'],account=boundary['account'])
    if boundary.get('rejected_json'):value['rejected_json']=boundary['rejected_json']
    if boundary.get('reenter_epoch') is not None:
        previous = _verified_undispatched_epoch(root,boundary,proposed,policy,sha,accepted_images)
        if not verify_only and (root/f"round_{boundary['round']:03d}").exists():
            raise ValueError('Archive the original undispatched preparation first')
        return dict(previous, status='verified_before_dispatch') if verify_only else previous
    if boundary_ref is not None and not any(boundary.get(k) for k in (
            'previous_account','astra_transfer','empty_tls','owner_repair','restored_workbench',
            'undispatched_stop','rejected_json')):
        if digest(boundary_ref['path'])!=boundary_ref['sha256'] or read(boundary_ref['path'])!=boundary:
            raise ValueError('The original boundary changed before dispatch')
        value['applied_boundary']=dict(boundary_ref)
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
                        or (boundary.get('empty_tls') or {}).get('explicit_partial_transport') or (boundary.get('empty_tls') or {}).get('sealed_final_transport') or (boundary.get('empty_tls') or {}).get('completed_program_result') or (boundary.get('empty_tls') or {}).get('retained_model_decision') or boundary.get('rejected_json')))):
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


def _retained_interrupted_wire(round_dir, round_index):
    """Only an authenticated locally terminated, unexecuted attempt. Never return text."""
    from .retained_commentary import _interrupted_message, _text_part
    from .retained_partial_gateway import _opaque_summary_projection
    from .retained_sse import canonical_response_events
    from agent_retarget.astra_client import APPROVED_ROUTES
    import hashlib, re
    def require(value, why):
        if not value: raise ValueError(why)
    m=Path(round_dir)/'model'
    require(not (m.parent/'program').exists() and not any((m/k).exists() for k in
          ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json',
           'response_retention.json','RECEIVED_IMAGES.json')), 'result exists')
    c=read(m/'call.json');w=c['transport'];t=c['request_target'];uid=c['request_uid']
    require(c['stage']=='reference.native_operation','wrong stage')
    route=tuple(c[x] for x in ('provider','base_url','model'))
    require(c['round']==round_index and re.fullmatch('[0-9a-f]{32,64}',uid) and
            c['status']=='invalid_response' and c.get('http_status') in (None,200) and
            c['provider_invocation_started'] is True and c['provider_invocation_committed'] is True and
            c['http_request_started'] is True and c['network_dispatch']=='response_received' and
            w['terminal_completed'] is False and not c.get('substantive_answer_received') and
            c.get('usage') is None and t['account_id']=='gateway_profile' and route[0]=='gateway' and
            route in APPROVED_ROUTES and route==tuple(t[x] for x in ('provider','base_url','model')) and
            t['response_mode']=='sse','request')
    for name,record in [('requests',c),('dispatch_targets',t)]:
        f=m/name/(uid+'.json')
        require(list(f.parent.glob('*.json'))==[f] and read(f)==record,'ledger')
    require(read(m/'dispatch_target.json')==t,'route')
    files={'input.json':'input_sha256','prompt.txt':'prompt_sha256','schema.json':'schema_sha256',
           'api_schema.json':'api_schema_sha256','stream_events.json':'stream_events_sha256',
           'dispatch_targets/'+uid+'.json':'request_target_sha256'}
    require(all(c[v]==digest(m/k) for k,v in files.items()),'digest')
    x=read(m/'ATTACHED_IMAGES.json')
    images=[dict(handle=r['record']['image_handle'],sha256=r['record']['image_sha256']) for r in x['images']]
    require(x['model_input_sha256']==c['input_sha256'] and images==c['evidence_images'] and
        [z['sha256'] for z in images]==c['dispatched_image_sha256'],'images')
    events=read(m/'stream_events.json');err=read(m/'error.json')
    require(events and len(events)==w['events'] and err['error']==c['transport_error'] and
            err['raw_response']=={'incomplete_stream_events':events},'retained wire')
    limit=events[-1].get('type')=='response.incomplete'
    seq=canonical_response_events(events[1:] if limit and events[0]=={'type':'response.metadata','headers':{}} else events);end=seq[-1];kind=end['type']
    proof=dict(request_uid=uid,stream_sha256=c['stream_events_sha256'],original_request_replayed=False,
               tool_items_executed=False,completed_response=False,output_item_complete=False,
               incomplete_text_bytes=0,event_count=len(events),event_text_matches_all_deltas=True,
               evidence_sha256={k:digest(m/k) for k in [*files,'dispatch_target.json','ATTACHED_IMAGES.json','error.json']})
    failure=None
    if kind=='response.failed' and (end.get('response',{}).get('error') or {}).get('code')=='subscription_sharing_usage_limit_exceeded':
        # Explicit, unanswered temporary capacity refusal. Never a cross-account switch.
        body=end['response'];rid=body['id']
        require(rid and body['status']=='failed' and body.get('output') in (None,[]) and body.get('usage') is None
            and body['model']==c['model'] and c['transport_error']=='Responses stream reported response.failed'
            and body['error']=={'type':'invalid_request_error','param':None,'code':'subscription_sharing_usage_limit_exceeded',
            'message':'The ChatGPT user has reached their Subscription Sharing usage limit. Ask the user to try again after their usage limit resets or use an API key instead.'}
            and [e['type'] for e in seq]==['response.created','response.in_progress','response.metadata','response.failed']
            and [e['sequence_number'] for e in seq] in ([0,1,2,4],[0,1,2,3])
            and seq[2]['response_id']==rid and all(e.get('response_id',rid)==rid and
            e.get('response',{}).get('id',rid)==rid and not e.get('response',{}).get('output') and not e.get('response',{}).get('usage') for e in seq)
            and all(e['response']['id']==rid and e['response']['model']==c['model'] for e in seq[:2])
            and digest(m/'RESPONSES_EVENT.json')==t['role_event_sha256'],'capacity response')
        proof.update(response_id=rid,fragment_kind='provider_interrupted_no_decision',provider_code=body['error']['code'])
        return dict(call_sha256=digest(m/'call.json'),request_uid=uid,
            request_ledgers_sha256={uid+'.json':digest(m/'requests'/(uid+'.json'))},explicit_partial_transport=proof)
    if limit:
        resp=end['response'];usage=resp['usage']
        require(c['transport_error']=='Responses stream reported response.incomplete' and resp['status']=='incomplete'
                and resp['incomplete_details']=={'reason':'max_output_tokens'} and not resp.get('error')
                and resp['model'] in t['accepted_response_models'] and resp['id']==seq[0]['response']['id']
                and usage['output_tokens']>0 and usage['total_tokens']==usage['input_tokens']+usage['output_tokens']
                and end['sequence_number']==len(seq)-1,'output limit')
        items=[z['item'] for z in seq if z.get('type')=='response.output_item.done']
        require(resp['output']==items and seq[-2]['type']=='response.output_item.done' and
                seq[-2]['sequence_number']==len(seq)-2 and seq[-2]['output_index']==len(items)-1 and
                all(o['type']=='reasoning' for o in items[:-1]),'terminal items')
        msg=items[-1]
        require(msg['type']=='message' and msg['phase']=='final_answer' and msg['role']=='assistant'
                and msg['status']=='incomplete' and seq[-3]['type']=='response.content_part.done'
                and msg['id']==seq[-3]['item_id'] and msg['content']==[seq[-3]['part']],'incomplete final item')
        seq=seq[:-2]
    elif kind=='response.failed':
        resp=end['response'];error=resp['error'];failure=error['code']
        require(c['transport_error']=='Responses stream reported response.failed' and
            resp['status']=='failed' and resp.get('output') in (None,[]) and resp.get('usage') is None and
            resp['id'] and resp.get('object')=='response','failed response')
        tmp={'server_error':('server_error','The server encountered a temporary generation error. Please retry.'),
             'service_error':('api_error','The model service could not complete the request.'),
             'upstream_error':('api_error','Lens upstream request failed'),
             'bad_response_body':('bad_response_body','upstream stream ended before terminal event'),
             'stream_timeout':('upstream_error','Upstream response stream timed out'),
             'upstream_stream_break':(None,'Upstream stream ended prematurely; safe to retry')}
        require(failure in tmp and tmp[failure]==(error.get('type'),error.get('message')) and
                not set(error)-{'code','message','param','type','request_id'},'not retryable')
        sideband_break=(failure=='upstream_stream_break'
            and error=={'code':'upstream_stream_break','message':'Upstream stream ended prematurely; safe to retry'}
            and set(end)=={'type','response'} and set(resp)=={'id','object','status','error'})
        seq=seq[:-1]
        if sideband_break and seq and seq[0].get('type')=='response.metadata' and set(seq[0])=={'type','headers'}:
            require(isinstance(seq[0]['headers'],dict),'sideband headers')
            seq=seq[1:]
        if failure=='upstream_stream_break':
            require(sideband_break and len(seq)>=3 and
                all(v['type']==kind and v['response']['id']==resp['id'] and v['response']['model']==c['model']
                    and v['response'].get('output')==[] for v,kind in zip(seq[:2],('response.created','response.in_progress'))),
                'explicit upstream break identity')
        if failure=='bad_response_body':
            require(seq==[{'error':dict(message='Upstream service temporarily unavailable',type='upstream_error',param='',code=None)}]
                and end['sequence_number']==0,'early failure')
            seq=[]
        if not seq:
            require(failure in ('bad_response_body','upstream_error') and end['sequence_number']==0,'early failure')
        else:
            require(seq[0]['type']=='response.created' and seq[0]['response']['id']==resp['id'] and
                    resp.get('model',c['model']) in t['accepted_response_models'] and
                    (sideband_break or end['sequence_number']>seq[-1]['sequence_number'] or
                    (end['sequence_number']==0 and failure=='service_error')),'failed identity')
        proof.update(response_id=resp['id'],provider_code=failure)
    elif kind=='error':
        require(end==dict(type='error',sequence_number=0,code='upstream_stream_read_error',
                   message='Upstream response stream was interrupted',param=None) and
                   err['error']=='Responses stream reported error','read error')
        seq=seq[:-1]
    else:
        require(err['error']=='Responses stream ended without response.completed','wire end')
    if seq:
        first=seq[0]['response'];rid=first['id']
        require(rid and first['model'] in t['accepted_response_models'] and seq[0]['type']=='response.created','begin')
        clean=[];last=-1;ids=set()
        for e in seq:
            k=e['type'];n=e['sequence_number']
            require(type(n)==int and (n==last+1 or (failure=='server_error' and last>=0 and
                    (n>last or n==last and k=='response.output_text.done' and clean[-1]['type']=='response.output_text.delta'))) and
                    e.get('response_id',rid)==rid and e.get('response',{}).get('id',rid)==rid and
                    e.get('model',first['model']) in t['accepted_response_models'],'order or identity')
            last=n
            if k=='keepalive' and set(e)=={'type','sequence_number'}:continue
            if k=='response.metadata':
                require(e['response_id']==rid and set(e)<={'type','sequence_number','response_id','metadata'}
                        and isinstance(e.get('metadata',{}),dict),'metadata')
                continue
            if k=='response.output_item.added':
                require(e['item']['id'] not in ids,'duplicate item')
                ids.add(e['item']['id'])
            if kind=='error' and k=='response.content_part.added' and _text_part(e.get('part'),'{}'):
                e=dict(e,part=dict(e['part'],text=''))
            clean.append(dict(e,sequence_number=len(clean)))
        seq=_opaque_summary_projection(clean)
        require(seq,'reasoning envelope')
        if failure=='stream_timeout' and len(seq)==1:
            require(first.get('output') in (None,[]) and first.get('error') is None and first.get('status')=='in_progress','timeout')
        else:
            start,=[i for i,e in enumerate(seq) if e['type']=='response.output_item.added' and e['item'].get('phase')=='final_answer']
            before=seq[:start];final=seq[start:];item=final[0]['item'];idx=final[0]['output_index']
            header=[e for e in before if e['type'] in ('response.created','response.in_progress','response.queued')]
            def verify(sequence,partial):
                body=[dict(e,sequence_number=i) for i,e in enumerate(sequence)]
                return _interrupted_message(dict(c,transport=dict(w,events=len(body))),
                    dict(error='Responses stream ended without response.completed',raw_response={'incomplete_stream_events':body}),
                    partial_final=partial)
            require(idx==sum(e['type']=='response.output_item.added' for e in before) and
                    all(e.get('output_index')==idx for e in final) and before[-1]['type'] in
                    ('response.output_item.done','response.created','response.in_progress','response.queued'),'unclosed prior output')
            has_comment=any(e.get('item',{}).get('phase')=='commentary' for e in before)
            if has_comment:
                if failure=='server_error':
                    # The terminal provider rejected the entire attempt. Validate final commentary
                    # against both independent seals, never deliver text across a missing delta.
                    completed=[e for e in before if e['type']=='response.output_item.done' and e['item'].get('phase')=='commentary']
                    closed,=completed
                    payload=closed['item']['content'][0]['text']
                    parts=[e for e in before if e['type']=='response.content_part.done']
                    endings=[e for e in before if e['type']=='response.output_text.done']
                    require(len(parts)==len(endings)==1 and _text_part(parts[0]['part'],payload)
                            and endings[0]['text']==payload,'commentary seals')
                    # A damaged commentary must not be used as content. Only the
                    # terminal failure, matching item boundaries and hashes are retained.
                    prior=None
                    if not verify(before,False):
                        require(all(e['type'] in ('response.created','response.in_progress','response.output_item.added',
                                'response.output_item.done','response.content_part.added','response.content_part.done',
                                'response.output_text.done','response.output_text.delta') for e in before)
                                and all(e['item']['type'] in ('reasoning','message') for e in before if 'item'in e)
                                and all(e.get('item_id',closed['item']['id'])==closed['item']['id'] for e in before)
                                and all(e.get('part',{}).get('type','output_text')=='output_text' for e in before)
                                and closed['item']['role']=='assistant' and closed['item']['status']=='completed'
                                and len(closed['item']['content'])==1 and len([e for e in before if e.get('item',{}).get('type')=='message'])==2,
                                'unusable commentary')
                        require(before[-1]==closed and len([e for e in before if e.get('type')=='response.output_item.added' and e['item'].get('phase')=='commentary'])==1 and all((e.get('item')or{}).get('phase') in (None,'commentary')for e in before),'non-commentary')
                        proof['event_text_matches_all_deltas']=False
                        proof['inert_commentary_gap']=True
                if proof.get('inert_commentary_gap'):
                    proof['damaged_commentary_seal_sha256']=hashlib.sha256(payload.encode()).hexdigest()
                else:
                    prior=verify(before,False)
                    require(prior and prior.get('public_commentary_items'),'commentary mismatch')
                    proof.update(prior_public_commentary_sha256=prior['public_commentary_sha256'])
            require(item['status'] in ('completed','in_progress') and item['type']=='message' and
                    item.get('content') in (None,[]),'opening status')
            final[0]=dict(final[0],item=dict(item,status='in_progress'))
            text=''.join(e['delta'] for e in final if e['type']=='response.output_text.delta')
            tail=final[-1]['type']
            if tail=='response.content_part.done':
                part=final.pop()
                require(_text_part(part['part'],text) and part['item_id']==item['id'] and
                        part['content_index']==0 and final[-1]['type']=='response.output_text.done','part mismatch')
            if final[-1]['type']=='response.output_text.done':
                closed=final.pop()
                require(closed['item_id']==item['id'] and closed['content_index']==0 and closed['text']==text,'text mismatch')
            result=verify(header+[dict(e,output_index=0) for e in final] if has_comment else before+final,True)
            require(result and result['item_id']==item['id'] and result['partial_final_sha256']==hashlib.sha256(text.encode()).hexdigest(),'partial mismatch')
            proof.update(response_id=rid,partial_final_sha256=result['partial_final_sha256'],incomplete_text_bytes=len(text.encode()))
    require(seq or failure in ('upstream_error','bad_response_body'),'missing stream')
    proof['fragment_kind']=('provider_output_limit_unexecuted' if limit else 'unsealed_final_upstream_read_error' if kind=='error' else
                    'provider_interrupted_no_decision' if failure else 'unsealed_final_content_done' if tail=='response.content_part.done'
                    else 'unsealed_final_text_done' if tail=='response.output_text.done' else 'unsealed_final_delta')
    return dict(call_sha256=digest(m/'call.json'),request_uid=uid,
                request_ledgers_sha256={uid+'.json':digest(m/'requests'/(uid+'.json'))},explicit_partial_transport=proof)



def _retained_interruption(round_dir,round_index):
    try:return _retained_interrupted_wire(round_dir,round_index)
    except (ValueError,TypeError,KeyError,IndexError,OSError,AttributeError):return None



def verified_output_limit_receipt(round_dir,round_index):
    original=_original_limit_receipt(round_dir,round_index)
    if original:return original
    proof=_retained_interruption(round_dir,round_index)
    if proof and proof['explicit_partial_transport']['fragment_kind']=='provider_output_limit_unexecuted':
        return proof
    return None



def empty_tls_receipt(round_dir, round_index):
    original=_original_transport_receipt(round_dir,round_index)
    terminal=(original or {}).get('terminal_provider_failure',{})
    if terminal.get('kind')=='failed_sse_no_answer' and terminal.get('code')=='upstream_error':
        parsed=_retained_interruption(round_dir,round_index)
        exact=(parsed or {}).get('explicit_partial_transport',{})
        if (exact.get('provider_code')=='upstream_error' and exact.get('fragment_kind')=='provider_interrupted_no_decision'
                and original['call_sha256']==parsed['call_sha256'] and original['request_uid']==parsed['request_uid']
                and terminal['events_sha256']==exact['stream_sha256']):
            return parsed
    return original or _retained_interruption(round_dir,round_index) or _retryable_gateway_transport(round_dir,round_index)



def _retryable_gateway_transport(round_dir, round_index):
    """Closed 502 or explicit response.failed with no sealed item. No replay,
    no inference, no generic retry on refusals. The owner still checks scope,
    cooldown, the original call and lease before any new provider action.
    """
    import json, hashlib, re
    from pathlib import Path
    def H(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError('Non-regular proof file')
        with path.open('rb') as file:
            return hashlib.file_digest(file,'sha256').hexdigest()
    def obj(path):
        return json.loads(path.read_bytes())
    try:
        rd=Path(round_dir)
        p=rd/'model'
        if rd.is_symlink() or p.is_symlink() or set(x.name for x in rd.iterdir())!={'model'}:
            return None
        allowed={'ATTACHED_IMAGES.json','IMAGE_DELIVERY.json','api_schema.json','schema.json','input.json',
                 'prompt.txt','dispatch_target.json','dispatch_targets','request_preparation','requests',
                 'call.json','error.json','RESPONSES_EVENT.json','stream_events.json'}
        if any(x.is_symlink() or x.name not in allowed for x in p.iterdir()):
            return None
        c=obj(p/'call.json')
        r=c['request_uid']
        if not isinstance(r,str) or not re.fullmatch('[0-9a-f]{32}',r):
            return None
        w=c['transport']
        t=c['request_target']
        if (c['round']!=round_index or round_index<1 or c.get('stage')!='reference.native_operation'
                or (c['provider'],c['model'])!=('gateway','model-current')
                or (t['provider'],t['account_id'],t['model'])!=('gateway','gateway_profile','model-current')
                or c.get('provider_invocation_committed') is not True or c.get('http_request_started') is not True
                or c.get('network_dispatch')!='response_received' or c.get('substantive_answer_received') is True
                or c.get('usage') is not None or w.get('terminal_completed') is not False
                or w.get('mode')!='responses_stream_requested'):
            return None
        f=r+'.json'
        led=p/'requests'/f
        target=p/'dispatch_targets'/f
        if (list((p/'requests').iterdir())!=[led] or list((p/'dispatch_targets').iterdir())!=[target]
                or obj(led)!=c or obj(target)!=t or obj(p/'dispatch_target.json')!=t):
            return None
        binds={k:H(p/k)for k in ('call.json','error.json','input.json','schema.json','api_schema.json','prompt.txt',
                               'dispatch_target.json','dispatch_targets/'+f,'requests/'+f,'ATTACHED_IMAGES.json')}
        if binds['dispatch_target.json']!=c['request_target_sha256'] or binds['dispatch_targets/'+f]!=c['request_target_sha256']:
            return None
        if any(binds[k]!=c[k.split('.')[0]+'_sha256']for k in ('input.json','schema.json','api_schema.json','prompt.txt')):
            return None
        err=obj(p/'error.json')
        if err['error']!=c['transport_error']:
            return None
        raw=err['raw_response']
        raw=json.loads(raw) if isinstance(raw,str) else raw
        if c.get('http_status')==502:
            if (c['status']!='transport_failed' or c['transport_error']!='Astra HTTP error 502'
                    or raw!={'error':{'type':'api_error','message':'Lens upstream request failed','code':'upstream_error'}}
                    or w.get('events')!=0 or w.get('wire_bytes')!=0 or c.get('stream_events_sha256')
                    or (p/'stream_events.json').exists()):
                return None
            code='http_502_lens_upstream_empty'
        elif (c.get('http_status') is None and c['status']=='invalid_response'
              and c['transport_error']=='Responses stream reported response.failed'):
            binds['stream_events.json']=H(p/'stream_events.json')
            events=obj(p/'stream_events.json')
            if (binds['stream_events.json']!=c['stream_events_sha256'] or not events or len(events)!=w.get('events')
                    or raw!={'incomplete_stream_events':events} or w['wire_bytes']<=0):
                return None
            # No delta is ever parsed as a decision. Explicit failure must be
            # final, with no other completion, sealed message or refusal.
            # The gateway can send one SSE failure instead of a non-2xx
            # status. Accept only the exact, completely empty reply shape.
            # No account change, retry scheduling or delta consumption here.
            if len(events)==1 and isinstance(events[0],dict):
                empty=events[0].get('response')
                error=empty.get('error') if isinstance(empty,dict) else None
                if (error in ({'code':'route_rate_limit_exceeded','message':'Rate limit exceeded'},
                              {'code':'upstream_timeout','message':'upstream did not respond within 120s'})
                        and events==[{'type':'response.failed','response':{
                            'id':'','object':'response','status':'failed','error':error}}]
                        and binds['requests/'+f]==binds['call.json']
                        and c.get('substantive_answer_received',False) is False
                        and c.get('provider_invocation_started') is True
                        and type(w['events']) is int and type(w['wire_bytes']) is int):
                    return dict(call_sha256=binds['call.json'],request_uid=r,
                        request_ledgers_sha256={f:binds['requests/'+f]},
                        terminal_provider_failure=dict(kind='explicit_provider_failed_retryable',
                            code=error['code'],proof=dict(evidence_sha256=binds,round=round_index,
                            request_uid=r)))
            tail=events[-1]
            end=tail['response']
            if (tail['type']!='response.failed' or end.get('status')!='failed'
                    or end.get('output') not in (None,[]) or end.get('usage') is not None
                    or end.get('error') not in ({'code':'upstream_error','message':'Upstream request failed'},
                     {'code':'upstream_error','message':'Unable to verify model access right now. Please retry.'})):
                return None
            state=0
            count=0
            for evt in events[:-1]:
                kind=evt['type']
                if kind=='response.metadata':
                    continue
                if state==0 and kind=='response.created' or state==1 and kind=='response.in_progress':
                    resp=evt['response']
                    if resp['status']!='in_progress' or resp.get('output') not in (None,[]) or resp.get('error') or resp.get('usage'):
                        return None
                    state+=1
                elif state==2 and kind=='response.output_item.added' and evt['item']['type']=='reasoning':
                    state=3
                    reason=evt['item']['id']
                elif state==3 and kind=='response.output_item.done' and evt['item']['type']=='reasoning' and evt['item']['id']==reason:
                    state=4
                elif state in (2,4) and kind=='response.output_item.added':
                    msg=evt['item']
                    if (msg.get('type'),msg.get('role'),msg.get('phase'),msg.get('content'))!=('message','assistant','final_answer',[]):
                        return None
                    ident=msg['id']
                    idx=evt['output_index']
                    if not ident or idx!=(0 if state==2 else 1):
                        return None
                    state=5
                elif state in (5,6) and (evt.get('item_id'),evt.get('output_index'),evt.get('content_index'))==(ident,idx,0):
                    if state==5 and kind=='response.content_part.added' and evt['part']['type']=='output_text' and evt['part']['text']=='':
                        state=6
                    elif state==6 and kind=='response.output_text.delta' and isinstance(evt['delta'],str):
                        count+=len(evt['delta'])
                    else:
                        return None
                else:
                    return None
            if state!=6 or not count:
                return None
            code='gateway_explicit_upstream_failure_unsealed'
        else:
            return None
        return dict(call_sha256=binds['call.json'],request_uid=r,request_ledgers_sha256={f:binds['requests/'+f]},
            terminal_provider_failure=dict(kind='explicit_provider_failed_retryable',code=code,
            proof=dict(evidence_sha256=binds,round=round_index,request_uid=r)))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError):
        return None

