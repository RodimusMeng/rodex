"""Resolve a source node or RGB frame on the archived control endpoint clock."""
from bisect import bisect_left, bisect_right
from pathlib import Path
import math
import hashlib
import json
import re
from ..common import atomic_text

from ..retarget.contact_ipc import indexed_session
from ..retarget.operation_contact_index import signed_json
from ..common import digest


def publish_node_page(directory, trial, result):
    """Expose exactly the requested measurements as one read-only workbench input."""
    if not result.get('available'):
        return result
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    page = {k: v for k, v in result.items() if k != 'contact_io'}
    page['replay_receipt_sha256'] = (trial.get('execution_receipt') or trial['result'])['sha256']
    payload = json.dumps(page, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    checksum = hashlib.sha256(payload.encode()).hexdigest()
    path = directory / ('node_' + checksum + '.json')
    if path.is_file():
        if path.is_symlink() or digest(path) != checksum:
            raise ValueError('Published node measurements have changed')
    else:
        atomic_text(path, payload)
    return {**result, 'workbench_input': {'handle': path.name, 'sha256': checksum}}


def page_inputs(directory):
    if directory is None:
        return {}
    inputs = {}
    for path in Path(directory).glob('node_*.json'):
        match = re.fullmatch(r'node_([a-f0-9]{64})[.]json', path.name)
        if match and path.is_file() and not path.is_symlink():
            inputs[path.name] = dict(path=path, sha256=match[1])
    return inputs


def node_window(trial, phases, frames, phase_id, source_frame=None, object_id=None):
    phase=phases[phase_id]
    first,last=phase['frame_range']
    if source_frame is not None and (type(source_frame) is not int or not first<=source_frame<=last):
        raise ValueError(f'{phase_id} covers original frames {first} through {last}')
    if ref:=trial.get('execution_receipt'):
        execution,_=signed_json(ref['path'],ref['sha256'])
        archive=Path(ref['path']).parent/'CONTACTS.json'
    else:
        result,_=signed_json(trial['result']['path'],trial['result']['sha256'])
        execution=result['execution']
        archive=Path(trial['path'])/'execution/CONTACTS.json'
    if not execution.get('independently_replayed') or not execution.get('full_source_coverage'):
        raise ValueError('Select a complete independent physical replay')
    signature=execution['input_sha256']['CONTACTS.json']
    with indexed_session(archive,signature) as rows:
        meta=rows.metadata() if hasattr(rows,'metadata') else {}
        if meta.get('format')!='dex.contact-arrow.v1':
            return dict(available=False, reason='This historical contact archive has no bound per-endpoint source clock in its manifest.',
                        phase_id=phase_id, phase_frame_range=[first,last],
                        available_tool='read_operation_trial_contacts')
        clock=meta['clocks']['source_s']
        if len(clock)!=len(rows) or not all(math.isfinite(t) for t in clock) or any(a>b for a,b in zip(clock,clock[1:])):
            raise ValueError('Invalid independent endpoint clock')
        start=bisect_left(clock,frames[first]['time_s'])
        stop=bisect_right(clock,frames[last]['time_s'])
        reply=dict(available=True,phase_id=phase_id,source_frames=[first,last],
                   phase_endpoint_slice=[start,stop],endpoint_slice_convention='start included, stop excluded',
                   archive_sha256=signature)
        if source_frame is None:
            selected=[(i,r) for i,r in enumerate(meta['batches']) if start<stop and r['first']<stop and start<=r['last']]
            reply['batch_ids']=[i for i,r in selected]
            reply['selected_batch_bytes']=sum(r['bytes'] for _,r in selected)
        else:
            t=frames[source_frame]['time_s']
            a,b=bisect_left(clock,t),bisect_right(clock,t)
            owners=[p for p,item in phases.items() if item['frame_range'][0]<=source_frame<=item['frame_range'][1]]
            nearest=[i for i in (a-1,b) if 0<=i<len(clock)]
            sample_ids=list(range(a,b)) if a<b else nearest
            samples=[]
            for i in sample_ids:
                data=rows.summary(i)
                if object_id is not None and object_id not in data:
                    raise ValueError(f'{object_id} unavailable at endpoint {i}; known objects: {sorted(data)}')
                samples.append(dict(endpoint=i, time_s=clock[i],
                                    time_relation='exact' if a<b else ('preceding' if i<a else 'following'),
                                    objects={object_id:data[object_id]} if object_id else data))
            image=Path(frames[source_frame]['path'])
            reply.update(source_frame=source_frame,source_time_s=t,all_phase_owners=owners,
                         exact_endpoint_slice=[a,b],exact_sample=bool(a<b),
                         rgb=dict(path=str(image),sha256=digest(image)),
                         neighboring_endpoints=nearest,samples=samples)
        reply['contact_io']=dict(rows.io)
    return reply
