"""Single Astra transport: one direct external HTTPS Responses request, no retries."""
import base64
import fcntl
import hashlib
import http.client
import json
import os
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from contextlib import contextmanager
from pathlib import Path

PROVIDER = 'alternate'
GATEWAY_BASE_URL = 'offline'
APPROVED_ROUTES = {
    ('alternate', os.environ.get('RODEX_ALTERNATE_URL'), 'model-default'): ('model-default',),
    ('alternate', os.environ.get('RODEX_ALTERNATE_URL'), 'model-prior'): ('model-prior',),
    ('nvidia', os.environ.get('RODEX_NVIDIA_URL'), 'openai/openai/model-default'):
        ('openai/openai/model-default', 'model-default'),
    ('nvidia',os.environ.get('RODEX_NVIDIA_URL'),'openai/openai/model-prior'): ('openai/openai/model-prior','model-prior'),
    ('gateway',os.environ.get('RODEX_GATEWAY_URL'),'model-prior'): ('model-prior',),
    ('gateway', os.environ.get('RODEX_GATEWAY_URL'), 'model-current'): ('model-current',),
    ('openai', os.environ.get('RODEX_OPENAI_URL'), 'model-prior'): ('model-prior',),
}
APPROVED_ROUTES = {k: v for k, v in APPROVED_ROUTES.items()
                   if k[1] and k[1].startswith('https://')}


def formal_responses(target):
    route=tuple(target.get(key) for key in ('provider','base_url','model'))
    return (target.get('response_mode')=='sse' and route in APPROVED_ROUTES
            and any(model in APPROVED_ROUTES[route] for model in ('model-prior','model-current')))



def managed_throttle(receipt):
    target = receipt.get('request_target') or {}
    wire = receipt.get('transport') or {}
    rate = receipt.get('rate_limit') or {}
    return (os.environ.get('DEX_ASTRA_PROVIDER_MANAGED_REQUESTS')=='1'
            and formal_responses(target) and 'max_concurrent_requests' not in target
            and receipt.get('http_status')==429 and receipt.get('usage') is None
            and wire.get('events')==wire.get('wire_bytes')==0 and wire.get('terminal_completed') is False
            and isinstance(rate.get('until_unix_s'),(int,float))
            and not receipt.get('substantive_answer_received'))


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str
    key: str = field(repr=False)
    provider: str = PROVIDER
    response_mode: str = 'json'
    explicit_profile: bool = False
    profile_directory: Path | None = field(default=None, repr=False)
    max_concurrent_requests: int | None = None
    proxy_url: str | None = None

    account_id: str | None = None

    def target(self):
        result = dict(provider=self.provider, base_url=self.base_url, model=self.model,
                    endpoint=self.base_url+'/responses', protocol='responses',
                    response_mode=self.response_mode,
                    accepted_response_models=list(APPROVED_ROUTES[(self.provider,self.base_url,self.model)]))
        if self.account_id is not None:
            result['account_id']=self.account_id
        if self.max_concurrent_requests is not None:
            result['max_concurrent_requests'] = self.max_concurrent_requests
        if self.proxy_url is not None:
            result['network_route']=dict(proxy_url=self.proxy_url,explicit_profile_proxy=True,environment_bypass_ignored=True)
        return result


class AstraError(RuntimeError):
    """Failure with safe provenance and response evidence for the caller to persist."""
    def __init__(self, message, *, status='transport_failed', provenance=None, raw_response=None):
        super().__init__(message)
        self.status = status
        self.provenance = provenance or {
            'provider': PROVIDER, 'base_url': None, 'model': None,
            'latency_s': 0.0, 'usage': None,
        }
        self.raw_response = raw_response


def validate_profile_proxy(value):
    """Only the explicitly authorized private loopback HTTP ingress is admitted."""
    if not isinstance(value,str):raise ValueError('Invalid private profile proxy')
    parsed=urllib.parse.urlsplit(value)
    if (parsed.scheme!='http' or parsed.hostname not in ('localhost',)
            or parsed.username or parsed.password or parsed.path not in ('','/')
            or parsed.query or parsed.fragment or not parsed.port):
        raise ValueError('Use a credential-free private loopback HTTP proxy')
    return 'http://'+parsed.hostname+':'+str(parsed.port)


class _ProfileProxy(urllib.request.ProxyHandler):
    """A profile route overrides NO_PROXY without mutating process environment.

    TLS remains end-to-end to the original target through CONNECT. There is no
    fallback to a direct or different proxy if this required ingress fails.
    """
    def __init__(self,proxy_url,*,gateway=False):
        self.profile_proxy=validate_profile_proxy(proxy_url)
        self.gateway=gateway
        super().__init__({('http' if gateway else 'https'):self.profile_proxy})

    def proxy_open(self,request,proxy,kind):
        if kind!='https' and not (self.gateway and kind=='http' and request.full_url==GATEWAY_BASE_URL+'/responses'):
            raise ValueError('The profile proxy cannot route this endpoint')
        parsed=urllib.parse.urlsplit(self.profile_proxy)
        request.set_proxy(parsed.netloc,'http')
        return None


def load_config(config_dir=None):
    selected = config_dir if config_dir is not None else os.environ.get('RODEX_PROFILE_DIR')
    explicit = selected is not None
    if not explicit:
        raise AstraError('Select a local profile explicitly')
    directory = Path(selected) if explicit else Path.home() / '.config/astra-api'
    try:
        settings = json.loads((directory / 'settings.json').read_text())
        base_url = settings['base_url'].rstrip('/')
        model = settings['model']
        provider = settings.get('provider', PROVIDER)
        # During a rolling cutover the old frozen workers keep settings.model.
        # The new release and its nested author use the same account's selected model.
        if provider == 'gateway' and settings.get('preferred_model') is not None:
            if settings['preferred_model'] != 'model-current' or settings.get('account_id') != 'gateway_profile':
                raise ValueError('Invalid selected Gateway account/model')
            model = settings['preferred_model']
        url = urllib.parse.urlsplit(base_url)
        if ((url.scheme != 'https' and (provider, base_url) != ('gateway', GATEWAY_BASE_URL))
                or not url.netloc or url.username or url.password
                or url.query or url.fragment or not isinstance(model, str) or not model.strip()):
            raise ValueError('Invalid Astra endpoint or model')
        if (provider, base_url, model) not in APPROVED_ROUTES:
            raise ValueError('Unapproved provider, endpoint or model')
        proxy_url = settings.get('proxy_url')
        if proxy_url is not None:proxy_url=validate_profile_proxy(proxy_url)
        if settings.get('proxy_required') and proxy_url is None:raise ValueError('Required private profile route is absent')
        if provider == 'nvidia':
            from .server_route_policy import validate as validate_server_route
            validate_server_route(directory, settings)
        mode = settings.get('response_mode')
        if mode is None:
            legacy_mode = os.environ.get('ASTRA_RESPONSE_STREAM', '0')
            if legacy_mode not in ('0','1'):raise ValueError('ASTRA_RESPONSE_STREAM must be 0 or 1')
            mode = 'sse' if legacy_mode == '1' else 'json'
        if mode not in ('json', 'sse'):raise ValueError('Invalid response_mode')
        if provider == 'nvidia' and (not explicit or 'response_mode' not in settings):
            raise ValueError('NVIDIA requires an explicit profile and response_mode')
        if provider == 'alternate' and model == 'model-prior' and (not explicit or proxy_url is not None or settings.get('response_mode')!='sse' or settings.get('account_id')!=directory.name):
            raise ValueError('Alternate 6.2 requires an explicit private direct SSE account profile')
        if provider == 'openai' and (not explicit or proxy_url is not None):
            raise ValueError('OpenAI requires an explicit, direct profile')
        if provider == 'gateway' and (not explicit or (proxy_url is not None and settings.get('proxy_required') is not True)
                                   or settings.get('response_mode') != 'sse'):
            raise ValueError('Gateway requires an explicit SSE profile; when proxied the route must be required')
        account=settings.get('account_id')
        if account is not None and (not isinstance(account,str) or account!=directory.name):
            raise ValueError('Profile identity must match its configured account directory')
        modern=formal_responses(dict(provider=provider,base_url=base_url,model=model,response_mode=mode))
        limit=settings.get('max_concurrent_requests',15 if provider=='nvidia' else None)
        if modern and os.environ.get('DEX_ASTRA_PROVIDER_MANAGED_REQUESTS') == '1':
            # Keep the original API account and shared rate/budget state.
            # The provider decides capacity for this admitted cohort.
            limit=None
        if limit is not None and (type(limit) is not int or not 1 <= limit <= (20 if modern else 15)):
            raise ValueError('Invalid per-account concurrent request limit')
        if provider in ('nvidia', 'openai', 'gateway') or (provider=='alternate' and modern):
            info = directory.stat()
            if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
                    or info.st_uid != os.getuid()):
                raise ValueError('Profile directory must be private mode 0700')
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise AstraError('Cannot load Astra settings.json: ' + type(exc).__name__) from None
    provenance = dict(provider=provider, base_url=base_url, model=model, latency_s=0.0, usage=None)
    # An explicit profile owns its private credential; never inherit another account.
    key = None if explicit else os.environ.get('RODEX_API_KEY')
    if key is None:
        try:
            with (directory / 'key').open() as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                    raise AstraError('Astra key file must be a regular file with mode 0600', provenance=provenance)
                key = stream.read().strip()
        except OSError as exc:
            raise AstraError('Cannot read Astra key file: ' + type(exc).__name__, provenance=provenance) from None
    if not key or any(c.isspace() for c in key):
        raise AstraError('Astra API key is empty or contains whitespace', provenance=provenance)
    if provider == 'gateway' and (not os.environ.get('RODEX_GATEWAY_KEY_PREFIX') or not key.startswith(os.environ['RODEX_GATEWAY_KEY_PREFIX'])):
        raise AstraError('The configured gateway key policy requires a matching prefix', provenance=provenance)
    return Config(base_url, model, key, provider, mode, explicit, directory.resolve(), limit, proxy_url,account)


@contextmanager
def _request_slot(config):
    """Host-wide advisory slots shared by processes using one private profile.

    Persistent slot files must never be deleted while workers are running.
    Kernel flock ownership ends on close or process exit, including SIGKILL.
    Waiting does not dispatch HTTP and does not consume the request timeout.
    """
    if config.max_concurrent_requests is None:
        yield None
        return
    directory = config.profile_directory/'request_slots'
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
            or info.st_uid != os.getuid()):
        raise ValueError('Request slot directory must be private mode 0700')
    started = time.monotonic()
    held = None
    try:
        while held is None:
            for index in range(config.max_concurrent_requests):
                fd = os.open(directory/(str(index)+'.lock'),
                             os.O_CREAT|os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW, 0o600)
                try:
                    info = os.fstat(fd)
                    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                            or info.st_uid != os.getuid()):
                        raise ValueError('Request slot file must be private mode 0600')
                    try:fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    held = fd
                    break
                finally:
                    if held != fd:os.close(fd)
            if held is None:time.sleep(.1)
        yield dict(max_concurrent_requests=config.max_concurrent_requests,
                   slot=index, wait_s=time.monotonic()-started)
    finally:
        if held is not None:os.close(held)


def _redact(value, key):
    if isinstance(value, str):
        return value.replace(key, '[REDACTED]')
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    if isinstance(value, dict):
        return {_redact(k, key): _redact(v, key) for k, v in value.items()}
    return value


def _invalid_constant(value):
    raise ValueError('Non-finite JSON constant: ' + value)


def extract_text(response):
    if not isinstance(response, dict):
        raise ValueError('Responses body must be an object')
    # Responses may send a commentary message before a typed final answer.
    # Keep the complete raw response for audit, and parse only the final message.
    items = response.get('output')
    if isinstance(items, list):
        final = [item for item in items if isinstance(item, dict)
                 and item.get('type') == 'message' and item.get('role') == 'assistant'
                 and item.get('phase') == 'final_answer']
        if final:
            if len(final) != 1:
                raise ValueError('Ambiguous final answer messages')
            content = final[0].get('content', [])
            if not content or any(part.get('type') != 'output_text' or
                                  not isinstance(part.get('text'), str) for part in content):
                raise ValueError('Invalid final answer content')
            return '\n'.join(part['text'] for part in content)
    if 'output_text' in response:
        text = response['output_text']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('No final output text')
        return text
    parts = []
    output = response.get('output', [])
    if not isinstance(output, list):
        raise ValueError('Invalid Responses output')
    for item in output:
        if not isinstance(item, dict) or not isinstance(item.get('content', []), list):
            raise ValueError('Invalid Responses output item')
        for content in item.get('content', []):
            if isinstance(content, dict) and content.get('type') == 'output_text':
                text = content.get('text')
                if not isinstance(text, str):
                    raise ValueError('Invalid output text')
                parts.append(text)
    text = '\n'.join(parts)
    if not text.strip():
        raise ValueError('No final output text')
    return text


def _image_url(path, *, data=None):
    if data is None:data = Path(path).read_bytes()
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'image/png'
    elif data.startswith(b'\xff\xd8\xff'):
        mime = 'image/jpeg'
    else:
        raise ValueError('Image must contain PNG or JPEG bytes')
    return 'data:' + mime + ';base64,' + base64.b64encode(data).decode('ascii')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def upstream_stream_cut(event):
    return isinstance(event,dict) and event.get('type')=='error' and event.get('code')=='upstream_http2_stream_error'


def _stream_response(response, deadline, events, progress, started):
    """Consume Responses SSE; only the terminal complete Response is usable.

    Event framing follows the official Responses streaming contract. Comments
    are keepalives, not text. Delta events never constitute a complete answer.
    The CPython urllib socket adapter keeps every blocking read inside the
    original absolute request deadline; no idle event extends that budget.
    """
    data=[]
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('Original Astra request deadline exhausted')
        raw_socket=getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
        if raw_socket is not None:raw_socket.settimeout(remaining)
        try:
            line=response.readline()
        except (http.client.IncompleteRead, http.client.RemoteDisconnected, ConnectionError, TimeoutError) as error:
            progress['interruption_type']=type(error).__name__
            partial=getattr(error,'partial',b'')
            progress['partial_line_bytes']=len(partial) if isinstance(partial,bytes) else 0
            progress['wire_bytes']+=progress['partial_line_bytes']
            raise AstraError('Responses stream ended without response.completed',status='invalid_response') from error
        if not line:
            raise AstraError('Responses stream ended without response.completed',status='invalid_response')
        progress['wire_bytes']+=len(line)
        if 'first_line_latency_s' not in progress:progress['first_line_latency_s']=time.monotonic()-started
        try:line=line.decode('utf-8').rstrip('\r\n')
        except UnicodeDecodeError:
            raise AstraError('Malformed Responses stream UTF-8',status='invalid_response') from None
        if line:
            field,_,value=line.partition(':')
            if field=='data':data.append(value[1:] if value.startswith(' ') else value)
            continue
        if not data:continue
        payload='\n'.join(data);data=[]
        if payload=='[DONE]':
            raise AstraError('Responses stream ended without response.completed',status='invalid_response')
        try:event=json.loads(payload,parse_constant=_invalid_constant)
        except (ValueError,TypeError):
            raise AstraError('Malformed Responses stream JSON',status='invalid_response') from None
        if not isinstance(event,dict):raise AstraError('Invalid Responses stream event',status='invalid_response')
        events.append(event)
        progress['last_event_latency_s']=time.monotonic()-started
        kind=event.get('type')
        if kind=='response.completed':
            final=event.get('response')
            if not isinstance(final,dict) or final.get('status')!='completed':
                raise AstraError('Invalid terminal Responses event',status='invalid_response')
            return final
        if upstream_stream_cut(event):
            progress['interruption_type']=event['code']
            raise AstraError('Responses stream ended without response.completed',status='invalid_response')
        if kind in ('response.failed','response.incomplete','error'):
            raise AstraError('Responses stream reported '+kind,status='invalid_response')


def _retain_incomplete_usage(events, provenance, target):
    """Keep the provider's billed counters even when the response has no usable decision."""
    if not events or events[0].get('type')!='response.created' or events[-1].get('type')!='response.incomplete':
        return
    first=events[0].get('response') or {}
    final=events[-1].get('response') or {}
    if (not first.get('id') or first['id']!=final.get('id') or final.get('status')!='incomplete'
            or final.get('model') not in target.get('accepted_response_models',[])
            or not isinstance(final.get('usage'),dict)):
        return
    provenance['usage']=final['usage']
    provenance['provider_incomplete_reason']=(final.get('incomplete_details') or {}).get('reason')
    if isinstance(provenance.get('response_target'),dict):
        provenance['response_target']['model']=final['model']


def infer(prompt: str, images: list[Path] | None = None, timeout: int = 300, output_schema=None,
          *, before_dispatch=None, developer_prefix=None, previous_response_id=None,
          history_items=(), prompt_cache_key=None, image_position="inline"):
    """Return text, provenance, usage and raw_response; fail explicitly on any error.

    The schema belongs to the caller. This transport never repairs, retries, or
    omits an image. The requested reasoning effort remains medium.
    """
    cli_profile = os.environ.get('DEX_RUA_CODEX_PROFILE')
    if cli_profile:
        if history_items or prompt_cache_key or image_position != "inline":
            raise ValueError("Ordered Responses input requires the Responses transport")
        if developer_prefix is not None:
            raise ValueError('Responses prefix requires the explicitly selected Responses transport')
        from .codex_prelude_transport import infer as infer_codex
        return infer_codex(cli_profile, prompt, images, timeout, output_schema,
                           before_dispatch=before_dispatch)
    start = time.monotonic()
    try:
        config = load_config()
    except AstraError as exc:
        exc.provenance['latency_s'] = time.monotonic() - start
        raise
    target = config.target()
    provenance = dict(provider=config.provider, base_url=config.base_url, model=config.model,
                      latency_s=0.0, usage=None, request_target=target,http_request_started=False)
    # Persist the immutable account/route before any possible HTTP dispatch.
    # Persistence failures propagate as host errors and never send a request.
    if developer_prefix is not None:
        if not isinstance(developer_prefix,str) or not developer_prefix.strip():
            raise ValueError('A scoped Responses prefix must be nonempty text')
        target['developer_prefix_sha256']=hashlib.sha256(developer_prefix.encode()).hexdigest()
    if before_dispatch is not None:before_dispatch(json.loads(json.dumps(target)))
    raw = None
    events=[]
    stream=False
    budget_reservation=None
    def settle_budget():
        if budget_reservation is None:return
        from .api_cost_guard import settle
        try:
            provenance['api_cost_settlement']=settle(budget_reservation,provenance.get('usage'),provenance.get('http_request_started'))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            # Preserve the real provider response and keep the reservation
            # charged. Accounting failure must not erase a real decision.
            provenance['api_cost_settlement_error']=type(exc).__name__

    try:
        if not isinstance(prompt, str) or not prompt.strip() or timeout <= 0:
            raise ValueError('A nonempty prompt and positive timeout are required')
        content = [{'type': 'input_text', 'text': prompt}]
        attached=[]
        from .image_payload import image_payload
        for path in images or []:
            image_sha, url = image_payload(path)
            attached.append(image_sha)
            content.append({'type': 'input_image', 'image_url': url})
        body = {'model': config.model, 'input': [{'role': 'user', 'content': content}],
                'reasoning': {'effort': 'medium'}}
        if image_position not in ("inline", "tail", "before_text"):
            raise ValueError("Unknown Responses attachment layout")
        visual = content[1:]
        if visual and image_position != "inline":
            text_item = {"role": "user", "content": content[:1]}
            image_item = {"role": "user", "content": visual}
            body["input"] = ([image_item, text_item] if image_position == "before_text" else [text_item, image_item])
        if history_items:
            if previous_response_id is not None or not developer_prefix:
                raise ValueError("Local history requires a scoped standalone request")
            from .rua.response_attachments import history_wire_items
            body["input"] = history_wire_items(history_items) + body["input"]
        if prompt_cache_key is not None:
            if not isinstance(prompt_cache_key,str) or not 1 <= len(prompt_cache_key) <= 64:
                raise ValueError("Invalid scoped Responses cache key")
            body["prompt_cache_key"] = prompt_cache_key
        if developer_prefix is not None:
            body['input'].insert(0,{'role':'developer','content':developer_prefix})
        if previous_response_id is not None:
            if not (config.provider == 'gateway' and config.response_mode == 'sse'
                    and isinstance(previous_response_id,str) and previous_response_id.startswith('resp_')):
                raise ValueError('A continuation needs a prior response from the same Gateway SSE route')
            body['previous_response_id'] = previous_response_id
        provenance['dispatched_image_sha256']=attached
        if config.provider in ('openai', 'gateway') or formal_responses(target):
            body['store'] = False
        if config.provider=='alternate' and formal_responses(target):
            # Local workbench programs remain in the structured response;
            # the upstream's unrelated API functions are not our tool table.
            body['tools']=[]
            body['tool_choice']='none'
        if output_schema is not None:
            body['text'] = {'format': {'type': 'json_schema', 'name': 'DEX_Astra', 'strict': True, 'schema': output_schema}}
        stream=config.response_mode=='sse'
        if stream:
            semantic=hashlib.sha256(json.dumps(body).encode('utf-8')).hexdigest()
            body['stream']=True
        wire_body = json.dumps(body).encode('utf-8')
        if stream:
            provenance['transport']=dict(mode='responses_stream_requested',events=0,wire_bytes=0,terminal_completed=False,
                semantic_body_sha256=semantic,wire_body_sha256=hashlib.sha256(wire_body).hexdigest(),
                request_payload_bytes=len(wire_body), image_position=image_position,
                prompt_cache_key=prompt_cache_key, previous_response_id_sent=previous_response_id is not None,
                original_request_timeout_s=timeout)
        request = urllib.request.Request(config.base_url + '/responses',
            data=wire_body, method='POST',
            headers={'Authorization': 'Bearer ' + config.key, 'Content-Type': 'application/json',
                     **({'Accept':'text/event-stream'} if stream else {})})
        handlers = [_NoRedirect()]
        if config.proxy_url is not None:
            handlers.append(_ProfileProxy(config.proxy_url,gateway=config.base_url==GATEWAY_BASE_URL))
        if (config.provider in ('openai', 'gateway') or (config.provider=='alternate' and formal_responses(target))) and config.proxy_url is None:
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        with _request_slot(config) as slot:
            if slot is not None:provenance['concurrency'] = slot
            if config.profile_directory is not None:
                from .rate_limit import remaining
                cooling=remaining(config.profile_directory)
                provider_managed = formal_responses(target) and 'max_concurrent_requests' not in target and (
                    os.environ.get('DEX_ASTRA_PROVIDER_MANAGED_REQUESTS')=='1')
                if cooling>0 and provider_managed:
                    entered=time.monotonic()
                    while cooling>0:
                        time.sleep(min(cooling,30.))
                        cooling=remaining(config.profile_directory)
                    provenance['provider_backoff_wait_s']=time.monotonic()-entered
                if cooling>0:
                    provenance['rate_limit']=dict(cooldown_remaining_s=cooling,http_dispatched=False)
                    raise AstraError('Astra account-profile cooldown active',status='rate_limit_cooldown')
            if config.provider=='nvidia' and formal_responses(target):
                from .nvidia_context import limit_output
                limit_output(config,body,opener,timeout)
                wire_body=json.dumps(body).encode('utf-8')
                request.data=wire_body
                provenance['transport'].update(wire_body_sha256=hashlib.sha256(wire_body).hexdigest(),
                    request_payload_bytes=len(wire_body),max_output_tokens=body['max_output_tokens'])
                provenance['transport']['semantic_body_sha256']=hashlib.sha256(json.dumps({k:v for k,v in body.items() if k!='stream'}).encode()).hexdigest()
            from .api_cost_guard import reserve
            budget_reservation=reserve(config.profile_directory,target)
            if budget_reservation is not None:
                provenance['api_cost_reservation']=budget_reservation
            wire_start = time.monotonic() if slot is not None or provenance.get('provider_backoff_wait_s') or budget_reservation is not None else start
            provenance['http_request_started'] = True
            try:
                with opener.open(request, timeout=timeout) as response:
                    if config.provider in ('nvidia', 'openai', 'gateway') or formal_responses(target):
                        provenance['response_target'] = dict(endpoint=response.geturl(), model=None)
                    if stream:provenance['transport']['headers_latency_s']=time.monotonic()-wire_start
                    if stream and response.headers.get_content_type()=='text/event-stream':
                        raw=_redact(_stream_response(response,wire_start+timeout,events,provenance['transport'],wire_start),config.key)
                    else:
                        # A compatible provider may return ordinary JSON despite the
                        # streaming request; retain and validate that actual response.
                        data=response.read()
                        try:raw=_redact(data.decode('utf-8'),config.key)
                        except UnicodeDecodeError:
                            raw=_redact(data.decode('utf-8',errors='replace'),config.key)
                            raise AstraError('Malformed Responses UTF-8',status='invalid_response') from None
                        try:raw=_redact(json.loads(raw,parse_constant=_invalid_constant),config.key)
                        except (ValueError,TypeError):
                            raise AstraError('Malformed Responses JSON',status='invalid_response') from None
                        if stream and config.explicit_profile:
                            raise AstraError('Explicit SSE profile received non-SSE response',status='invalid_response')
            except urllib.error.HTTPError as exc:
                # Consume an HTTP rejection while it still owns its wire slot.
                try:exc.astra_error_body = exc.read()
                finally:exc.close()
                raise
        if isinstance(raw, dict):
            provenance['usage'] = raw.get('usage')
            if config.provider in ('nvidia', 'openai', 'gateway') or formal_responses(target):
                response_model = raw.get('model')
                provenance['response_target']['model'] = raw.get('model')
                accepted_model = response_model in target['accepted_response_models']
                if config.provider in ('openai', 'gateway') and isinstance(response_model, str):
                    # Responses can identify the dated snapshot selected by the public alias.
                    expected_prefix = config.model+'-'
                    snapshot = response_model.removeprefix(expected_prefix)
                    parts = snapshot.split('-')
                    accepted_model |= (response_model.startswith(expected_prefix)
                                       and [len(part) for part in parts] == [4, 2, 2]
                                       and all(part.isascii() and part.isdecimal() for part in parts))
                if (provenance['response_target']['endpoint'] != target['endpoint']
                        or not accepted_model):
                    raise AstraError('Response endpoint or model differs from declared route',status='invalid_response')
            if raw.get('error') or ('status' in raw and raw['status'] != 'completed'):
                raise AstraError('Responses API reported failure')
        try:
            text = extract_text(raw)
        except ValueError as exc:
            raise AstraError(str(exc), status='invalid_response') from None
        provenance['latency_s'] = time.monotonic() - start
        if config.profile_directory is not None:
            from .rate_limit import completed
            completed(config.profile_directory)
        if stream:
            provenance['transport'].update(events=len(events),terminal_completed=bool(events))
        settle_budget()
        return dict(provenance, text=text, raw_response=raw,
                    **({'stream_events':_redact(events,config.key)} if events else {}))
    except urllib.error.HTTPError as exc:
        provenance['http_status']=exc.code
        if exc.code==429 and config.profile_directory is not None:
            from .rate_limit import rejected
            provenance['rate_limit']=rejected(config.profile_directory,exc.headers.get('Retry-After') if exc.headers else None)
        try:
            data = exc.astra_error_body if hasattr(exc, 'astra_error_body') else exc.read()
            raw = _redact(data.decode('utf-8', errors='replace'), config.key)
            try:
                raw = json.dumps(_redact(json.loads(raw), config.key))
            except ValueError:
                pass
        except OSError:
            raw = None
        failure = AstraError('Astra HTTP error ' + str(exc.code))
    except AstraError as exc:
        failure = exc
    except (OSError, http.client.HTTPException, ValueError, TypeError, urllib.error.URLError) as exc:
        why=getattr(exc,'reason',exc)
        if provenance.get('http_request_started') and isinstance(why,(ConnectionError,TimeoutError,http.client.IncompleteRead)):
            provenance['retryable_connection_failure']=type(why).__name__
        failure = AstraError('Astra request failed: ' + _redact(str(exc), config.key))
    provenance['latency_s'] = time.monotonic() - start
    failure.provenance = provenance
    if events:
        safe_events=_redact(events,config.key)
        failure.stream_events=safe_events
        _retain_incomplete_usage(safe_events,provenance,target)
        if raw is None:raw={'incomplete_stream_events':safe_events}
        provenance['transport'].update(events=len(events),terminal_completed=False)
    failure.raw_response = raw
    settle_budget()
    raise failure from None
