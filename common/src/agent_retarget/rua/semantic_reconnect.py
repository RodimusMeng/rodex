"""Retry an interrupted read inside its original semantic role and keep each charged attempt."""
from pathlib import Path
import random
import time
from agent_retarget.astra_client import AstraError
from agent_retarget.common import dump


def _overload_delay(events):
    if not events or events[0].get('type') != 'response.created':
        return None
    final = events[-1]
    if final.get('type') != 'response.failed':
        return None
    initial = events[0].get('response') or {}
    response = final.get('response') or {}
    if not isinstance(initial, dict) or not isinstance(response, dict):
        return None
    failure = response.get('error')
    if (not isinstance(failure, dict) or not initial.get('id') or response.get('id') != initial['id']
            or not initial.get('model') or response.get('model') != initial['model']
            or response.get('status') != 'failed'
            or failure.get('code') != 'server_error'
            or (failure.get('type') != 'service_unavailable_error'
                and not (failure.get('type') is None and response.get('output') == []
                         and str(failure.get('message','')).startswith('Response payload is not completed: <TransferEncodingError:')))):
        return None
    if any(event.get('type') == 'response.output_item.done'
           and event.get('item',{}).get('type') == 'message' for event in events):
        return None
    headers = failure.get('headers') or {}
    if not isinstance(headers, dict):
        return 0
    milliseconds = str(headers.get('retry-after-ms', ''))
    seconds = str(headers.get('retry-after', ''))
    if milliseconds.isascii() and milliseconds.isdigit() and len(milliseconds) <= 10:
        return int(milliseconds) / 1000
    if seconds.isascii() and seconds.isdigit() and len(seconds) <= 7:
        return int(seconds)
    return 0


def retryable(error):
    from agent_retarget.astra_client import upstream_stream_cut, managed_throttle
    if managed_throttle(error.provenance):return True
    events=getattr(error,'stream_events',())
    if events and upstream_stream_cut(events[-1]):return True
    if _overload_delay(events) is not None: return True
    if error.provenance.get('retryable_connection_failure'):return True
    if error.provenance.get('http_status') in (502, 503, 504):
        return True
    return str(error) == 'Responses stream ended without response.completed'


def receive(invoke, ledger, request_hash, *, sleep=time.sleep, limit=3, timeout=None):
    deadline=time.monotonic()+2*timeout if timeout else None
    for number in range(1, limit+1):
        try:
            if deadline is None:return invoke()
            return invoke(max(1,min(timeout,int(deadline-time.monotonic()))))
        except AstraError as error:
            events=getattr(error,'stream_events',())
            if events:
                dump(ledger/'INTERRUPTED_STREAM.json', events)
            provider_delay = _overload_delay(events)
            delay = max(provider_delay or 0, random.uniform(1,2)*2**(number-1))
            receipt = dict(request_sha256=request_hash,status=error.status,
                           message=str(error),provenance=error.provenance,
                           response_body='' if events else str(error.raw_response or '')[:1800],
                           last_event=events[-1].get('type') if events else None,attempt=number)
            if provider_delay is not None:
                receipt.update(provider_retry_after_s=provider_delay,
                               retry_not_before_unix=time.time()+provider_delay)
            dump(ledger/'ERROR.json',receipt)
            if (number==limit or not retryable(error) or not (ledger/'REQUEST.json').is_file()
                    or (deadline is not None and deadline-time.monotonic()<delay+8)):
                raise
            # Previous wire attempts remain visible to the existing accounting reader.
            # Publication of parsed model output or tool calls happens only after return.
            archive=ledger.with_name(f'{ledger.name}_interrupted_{number:02d}')
            ledger.rename(archive)
            sleep(delay)


def verify_scan(path, retained, target, release):
    import json
    from agent_retarget.common import digest
    origin=Path(retained.get('original_scan',path)).resolve(strict=True)
    if origin.name!='01_scan.json' or origin.parent.parent!=path.resolve().parent.parent:
        raise ValueError('Scan outside this episode')
    ledger=origin.parent/'transport/01_scan'
    request=json.loads((ledger/'REQUEST.json').read_bytes())
    reply=json.loads((ledger/'RESPONSE.json').read_bytes())
    payload=ledger/'OUTPUT.txt'
    for key in ('request_sha256','image_sha256','request_target'):
        if not request[key]==reply[key]==retained[key]:
            raise ValueError('Scan request, response and retained role differ')
    if (not release or reply.get('status')!='received' or not request.get('runtime_release_sha256')==release==reply.get('runtime_release_sha256')
        or reply['response_id']!=retained.get('thread_id') or reply['output_sha256']!=digest(payload)
        or reply['request_target']!=target):
        raise ValueError('Foreign or incomplete scan receipt')
    message=payload.read_text().strip()
    if message.startswith('```json\n') and message.endswith('\n```'):
        message=message.split('\n',1)[1][:-4].strip()
    if json.loads(message)!=retained['value']:
        raise ValueError('Scan result differs from provider output')
