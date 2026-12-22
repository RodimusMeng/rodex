"""Resolve original public fields by round and JSON pointer, without recursive paging."""
import hashlib
import json
from pathlib import Path
import re

from agent_retarget.common import atomic_text, verified_digest
from .program import Tool, ToolFeedbackError

INLINE_BYTES=18000
MAX_EXPORT_BYTES=8*1024*1024
HANDLE=re.compile(r'history_([a-f0-9]{64})\.json')


def find_field(history, round_index, path):
    if not 0 <= round_index < len(history):
        raise ToolFeedbackError('Choose a completed round of this same owner.')
    value=history[round_index]
    parent=''
    tokens=path[1:].split('/') if path.startswith('/') else ()
    if path and not tokens: raise ToolFeedbackError('Use an exact JSON pointer, or an empty path for that round.')
    for key in tokens:
        key=key.replace('~1','/').replace('~0','~')
        if isinstance(value,dict) and key in value:
            value=value[key]
        elif isinstance(value,list) and re.fullmatch(r'0|[1-9][0-9]{0,15}',key) and int(key)<len(value):
            value=value[int(key)]
        else:
            children=(list(value)[:12] if isinstance(value,dict) else [])
            return dict(found=False,resolved_parent=parent,missing_field=key,
                        child_keys=children,array_length=len(value) if isinstance(value,list) else None)
        parent+='/'+key.replace('~','~0').replace('/','~1')
    return dict(found=True,value=value)


def resolve_history_export(root, name):
    match=HANDLE.fullmatch(name)
    if match is None:
        return None
    path=Path(root)/'history_exports'/name
    if not path.is_file():return None
    identity=match.group(1)
    if verified_digest(path)!=identity: raise ToolFeedbackError('Exported history is not the same sealed evidence.')
    return dict(path=str(path),sha256=identity)


def browse(history, query):
    import itertools
    mode=query['mode']
    if mode=='outline':
        r=query['round_index']; path=query.get('path','')
        found=find_field(history,r,path)
        if not found['found']:return found
        v=found['value']; offset=query.get('offset',0); limit=query.get('limit',16)
        key_count=len(v) if isinstance(v,(dict,list)) else 0
        keys=itertools.islice(v if isinstance(v,dict) else range(key_count),offset,offset+limit)
        def field(k):
            item=v[k]
            pointer=path+'/'+str(k).replace('~','~0').replace('/','~1')
            return dict(key=k,type=type(item).__name__,length=len(item) if isinstance(item,(dict,list,str)) else None,
                        ref=dict(round_index=r,path=pointer))
        rows=[field(k) for k in keys]
        return dict(storage='outline',type=type(v).__name__,child_count=key_count,
                    length=len(v) if isinstance(v,(dict,list,str)) else None,children=rows,
                    **({'refs':[dict(round_index=r,path=path)]} if not key_count else {}),
                    next_offset=offset+len(rows) if offset+len(rows)<key_count else None)
    limit=query.get('limit',12); end=min(len(history),query.get('before_round',len(history)))
    start=query.get('from_round',0)
    exact=query.get('round_index')
    if exact is not None:
        if not 0<=exact<len(history):raise ToolFeedbackError('Choose a completed round of this same owner.')
        start,end=max(start,exact),min(end,exact+1)
    rows=[]
    result_refs=[]
    for r in range(end-1,start-1,-1):
        record=history[r]
        calls=record.get('execution',{}).get('tool_calls',())
        is_round=not any(k in query for k in ('tool','ok','contains'))
        if is_round:
            rows.append(dict(round_index=r,explanation=str(record.get('explanation',''))[:280],
                            public_refs=dict(round=dict(round_index=r,path=''),
                                explanation=dict(round_index=r,path='/explanation'),
                                result=dict(round_index=r,path='/execution/value'),
                                calls=dict(round_index=r,path='/execution/tool_calls'))))
            if len(rows)==limit:break
            continue
        # An explicit one-round text search also finds its public program conclusion.
        # Never traverse historical tool bodies or search other rounds for this request.
        if exact is not None and 'contains' in query and 'tool' not in query and 'ok' not in query:
            result=record.get('execution',{}).get('value')
            text=result.get('reason') if isinstance(result,dict) else result
            if isinstance(text,str) and query['contains'].casefold() in text.casefold():
                path='/execution/value/reason' if isinstance(result,dict) else '/execution/value'
                pointer=dict(round_index=r,path=path)
                result_refs.append(pointer)
        for i,c in reversed(list(enumerate(calls))):
            if 'tool' in query and c.get('name')!=query['tool']:continue
            fb=c.get('feedback') or {}
            if 'ok' in query and fb.get('ok') is not query['ok']:continue
            if 'contains' in query:
                # A compact literal filter over the round summary and public call arguments/errors.
                text=str(record.get('explanation',''))+str(c.get('kwargs',{}))+str(c.get('args',()))+str(fb.get('error',''))
                if query['contains'].casefold() not in text.casefold():continue
            path=f'/execution/tool_calls/{i}'
            rows.append(dict(round_index=r,tool=c.get('name'),ok=fb.get('ok'),
                public_refs={k:dict(round_index=r,path=path+s) for k,s in (
                    ('call',''),('arguments','/kwargs'),('positional','/args'),('value','/feedback/value'),
                    ('error','/feedback/error'))}))
        if len(rows)>=limit:
            # Retain all hits in the boundary round so the next cursor skips none.
            break
    return dict(storage='matches',matches=rows,
                next_before_round=rows[-1]['round_index'] if rows and exact is None else None,
                **({'refs':result_refs} if result_refs else {}))


def tool(history, root, export=True, *, discovery=False):
    root=Path(root)
    def read_history_evidence(refs=None, to_workbench=False, query=None):
        if query is not None:
            if refs is not None or to_workbench:
                raise ToolFeedbackError('Use query to locate fields, then refs to read or export them.')
            if query['mode']=='outline' and 'round_index' not in query:
                raise ToolFeedbackError('Supply the completed round to outline, or use search.')
            return browse(history,query)
        if not refs:raise ToolFeedbackError('Supply exact refs or a query.')
        addresses=[(r['round_index'],r['path'],tuple(r.get('slice',()))) for r in refs]
        if len(set(addresses))!=len(addresses):raise ToolFeedbackError('List distinct public history references.')
        results=[]
        for ref in refs:
            row=find_field(history,ref['round_index'],ref['path'])
            if not discovery and not row['found']:row=dict(found=False)
            if row['found'] and 'slice' in ref:
                a,b=ref['slice']; v=row['value']
                if not isinstance(v,(str,list,dict)) or not 0<=a<=b:
                    row.update(slice_status='not_sliceable' if not isinstance(v,(str,list,dict)) else 'invalid_range')
                else:
                    end=min(b,len(v)); start=min(a,end)
                    row.update(source_length=len(v), resolved_slice=[start,end],
                               slice_status='clipped_to_stored_extent' if (a,b)!=(start,end) else 'exact')
                    row['value']=({k:v[k] for k in list(v)[start:end]} if isinstance(v,dict) else v[start:end])
            results.append(dict(ref,**row))
        payload=json.dumps(dict(fields=results),allow_nan=False,ensure_ascii=False,separators=(',',':'))
        data=payload.encode()
        if not to_workbench and len(data)<=INLINE_BYTES:
            return dict(fields=results, storage='inline_exact')
        if not export or len(data)>MAX_EXPORT_BYTES:
            raise ToolFeedbackError('Select a narrower exact JSON pointer or fewer distinct fields.')
        # The complete authorized leaf is one JSON artifact, not hundreds
        # of model-facing pages. Resolve it by digest in the same workbench.
        digest=hashlib.sha256(data).hexdigest()
        handle='history_'+digest+'.json'
        path=root/'history_exports'/handle
        if not path.is_file():
            path.parent.mkdir(exist_ok=True)
            atomic_text(path,payload)
        if verified_digest(path)!=digest:raise ToolFeedbackError('History export differs from the selected fields.')
        return dict(storage='exact_workbench_export',input_handle=handle,mount_path='/inputs/'+handle,
                    sha256=digest,bytes=len(data),references=refs)
    address=dict(type='object',required=['round_index','path'],additionalProperties=False,
                 properties=dict(round_index=dict(type='integer',minimum=0),path=dict(type='string',maxLength=2048)))
    search = dict(type='object',additionalProperties=False,required=['mode'],properties=dict(
        mode=dict(enum=['outline','search']),round_index=dict(type='integer',minimum=0),
        from_round=dict(type='integer',minimum=0),before_round=dict(type='integer',minimum=0),
        path=dict(type='string',maxLength=2048),offset=dict(type='integer',minimum=0),
        limit=dict(type='integer',minimum=1,maximum=24),tool=dict(type='string',maxLength=100),
        ok=dict(type='boolean'),contains=dict(type='string',minLength=1,maxLength=100)))
    if discovery:address['properties']['slice']=dict(type='array',minItems=2,maxItems=2,
                                                      items=dict(type='integer',minimum=0))
    return Tool('read_history_evidence',
                'Directly fetch exact fields across completed rounds using JSON pointers. '
                'Small fields return their original values; a large control or result is one sealed read-only workbench JSON, not many model pages. '
                'Choose to_workbench=true for a complete specified leaf in /inputs. No extra execution is started.'
                + (' To locate a field, query={mode:"search", tool?:..., contains?:...} or '
                   'query={mode:"outline", round_index:..., path?:...}. Use the returned refs. '
                   'Optional ref.slice reads an exact half-open range.' if discovery else ''),
                read_history_evidence,dict(type='object',required=[] if discovery else ['refs'],additionalProperties=False,
                    properties=dict(refs=dict(type='array',minItems=1,maxItems=12,items=address),
                    to_workbench=dict(type='boolean'),**({'query':search} if discovery else {}))),dict(type='object'))
