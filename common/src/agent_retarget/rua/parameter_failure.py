"""Exact old HTTP 400 parameter failure, for a specific authorized model change."""
from pathlib import Path
import hashlib
import json
import re


def digest(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def proof_for(session,n,role,*,round_dir=None):
    session=Path(session).resolve(strict=True)
    rd=Path(round_dir).resolve(strict=True) if round_dir is not None else session/f'round_{n:03d}'
    packet=rd/'model'
    call=read(packet/'call.json');uid=call['request_uid'];target=call['request_target'];transport=call['transport']
    error=read(packet/'error.json')
    if (not re.fullmatch('[0-9a-f]{32}',uid) or call['stage']!=role or call['round']!=n
            or (target['provider'],target['model'],target['account_id'])!=('gateway','model-prior','gateway_profile')
            or call['status']!='transport_failed' or call['http_status']!=400 or call['transport_error']!='Astra HTTP error 400'
            or error['error']!=call['transport_error'] or call['usage'] is not None or call.get('substantive_answer_received') is True
            or call.get('response_received') is True or call.get('network_dispatch')!='response_received'
            or not all(call[k] is True for k in ('provider_invocation_committed','provider_invocation_started','http_request_started'))
            or transport['events']!=0 or transport['wire_bytes']!=0 or transport['terminal_completed'] is not False
            or (rd/'program').exists() or any((packet/name).exists() for name in ('response.json','decision.json','raw_response.txt',
                'stream_events.json','RETAINED_FINAL_SSE_ITEM.json','RECEIVED_IMAGES.json','response_retention.json'))):
        raise ValueError('Original request is not the exact answer-free parameter failure')
    raw=error['raw_response'];body=json.loads(raw) if isinstance(raw,str) else raw
    detail=body['error']
    if (detail.get('type')!='invalid_request_error' or detail.get('code')!='invalid_request_error'
            or not re.fullmatch(r'The request could not be processed\. \(request id: [A-Za-z0-9_-]+\)',detail.get('message',''))):
        raise ValueError('Provider policy/rejection or unrelated 400 remains held')
    requests=list((packet/'requests').glob('*.json'));dispatches=list((packet/'dispatch_targets').glob('*.json'))
    if (requests!=[packet/'requests'/f'{uid}.json'] or dispatches!=[packet/'dispatch_targets'/f'{uid}.json']
            or read(requests[0])!=call or read(dispatches[0])!=target or read(packet/'dispatch_target.json')!=target
            or digest(dispatches[0])!=call['request_target_sha256']):
        raise ValueError('Other or conflicting original request ledger')
    for name,key in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
        if digest(packet/name)!=call[key]:raise ValueError('Original request bytes changed')
    if (read(packet/'input.json')['tools']!=read(session/'TOOLS.json')
            or digest(packet/'RESPONSES_EVENT.json')!=target['role_event_sha256']):
        raise ValueError('Original tool table or role history changed')
    prepared=list((packet/'request_preparation').glob('*.json'))
    if len(prepared)!=1 or prepared[0].stem!=call['preparation_uid']:
        raise ValueError('Original request preparation identity differs')
    files=[*requests,*dispatches,*prepared,*(packet/name for name in ('call.json','error.json','input.json','prompt.txt',
        'schema.json','api_schema.json','dispatch_target.json','RESPONSES_EVENT.json','ATTACHED_IMAGES.json','IMAGE_DELIVERY.json'))]
    return dict(schema='dex-original-parameter-failure-v1',session=str(session),round=n,stage=role,
                request_uid=uid,old_model=target['model'],account=target['account_id'],new_model='model-current',
                files={str(path.relative_to(rd)):digest(path) for path in files},
                original_error=detail,provider_invocation_committed=True,formal_answer_received=False,
                original_program_started=False)


def validate_archived(session,boundary,boundary_path):
    """The current stage consumes the original immutable rejected request."""
    claim=boundary.get('parameter_failure')
    if claim is None:return None
    root=Path(session).resolve(strict=True);path=Path(boundary_path).resolve(strict=True)
    archive=path.parent/'before/empty_parameter_failure_round'
    proof=claim['proof'];approval=claim['authorization']
    if (claim['archive']!=str(archive) or (root/f"round_{boundary['round']:03d}").exists()
            or proof_for(root,boundary['round'],boundary['stage'],round_dir=archive)!=proof
            or approval['approved_request_uid']!=proof['request_uid']
            or approval['target_runtime']!=boundary['target_runtime']
            or approval['required_new_model']!=proof['new_model']
            or boundary['account']!=proof['account'] or boundary['provider']!='gateway'
            or boundary['target_implementation_sha256']==boundary['original_package']['sha256']):
        raise ValueError('Original parameter failure, model change, or archived evidence changed')
    return proof
