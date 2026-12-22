"""Resolve archived *field shapes* using this owner's public replay tools only."""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .history_index import HANDLE, find_field, resolve_history_export, tool
from .program import ToolFeedbackError, current_tool_call

_GT='owner_gt_review'
_SUPPORT='support_transfer'
_OWNER={_GT,_GT+'/checks','physical_valid','completed_replay','earliest_failure','owner_source_assessment'}
_PTR=re.compile(r'/execution/tool_calls/([0-9]+)/feedback/value/(.+)')
# Audited reduction with a loop over all selected transfers. Other scripts keep
# the exact original row count, including scripts indexing into fixed positions.
_REDUCTION = None


def require(ok, message):
    if not ok:
        raise ToolFeedbackError(message)


def field_layout(fields):
    """Describe a complete public leaf or a group from one trial. No case values."""
    out=[]; owners=set(); objects=set()
    for f in fields:
        m=_PTR.fullmatch(f.get('path',''))
        if not m or f.get('found') is not True or 'slice' in f:
            return None
        field=m[2]
        if field==_SUPPORT:
            v=f.get('value') or {}
            if not isinstance(v,dict) or not v.get('series_receipt') or not isinstance(v.get('object_id'),str):
                return None
            objects.add(v['object_id'])
        elif field in _OWNER:
            owners.add((f['round_index'],m[1]))
        else:
            return None
        out.append(field)
    if len(owners)<=1 and len(objects)<=1 and {_GT,_GT+'/checks',_SUPPORT}.intersection(out):
        return out


def capture(path, record, bench):
    """Optional shape metadata on a sealed input. No effect on ordinary jobs."""
    name=HANDLE.fullmatch(path.name)
    if not name or name[1]!=record['sha256'] or _legacy().get(name[1],{}).get('trial_group_sha256'):
        return
    try:
        fields=json.loads(path.read_bytes())['fields']
        layout=field_layout(fields)
    except (TypeError,ValueError,KeyError,AttributeError):
        return
    if layout and hasattr(bench,'library_public_history'):
        # Tag only leaves from the actual owner tools. A phase-specific review
        # or a manually exported Path with the same suffix is not a full review.
        try:
            view=PublicReplies(bench)
            source=set()
            for item,kind in zip(fields,layout):
                index=item['round_index']; j=int(_PTR.fullmatch(item['path'])[1])
                call=view[index]['execution']['tool_calls'][j]
                if call.get('name')!=('inspect_operation_episode'if kind==_SUPPORT else 'run_operation_trial'):return
                if find_field(view,index,item['path']).get('value')!=item['value']:return
                reply=call['feedback']
                if reply.get('ok') is not True:return
                v=reply['value']
                card=(v.get('source_task_card_sha256') if kind==_SUPPORT else
                      ((v.get(_GT) or {}).get('source_task_card') or {}).get('sha256'))
                group=(v.get('preflight_id'),v.get('reference_version'),card)
                if not all(isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) for x in group):return
                source.add(group)
            if len(source)!=1:return
        except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError):
            return
        marker=sha256(json.dumps(next(iter(source)),separators=(',',':')).encode()).hexdigest()
        record['history_layout']=dict(fields=layout,trial_group_sha256=marker)
        if _SUPPORT in layout:
            record['history_layout']['role']=fields[layout.index(_SUPPORT)]['value']['object_id']


@lru_cache(maxsize=1)
def _legacy():
    return {}


def slot_layout(meta):
    return meta.get('history_layout') or _legacy().get(meta['sha256'],{})


def contracts(slots,needed):
    out={}
    for key in needed:
        match=HANDLE.fullmatch(key)
        if not match: continue
        meta=slots[key]
        if meta['sha256']!=match[1]:return {}
        fields=slot_layout(meta).get('fields')
        if not isinstance(fields,list) or not fields or any(x not in _OWNER|{_SUPPORT} for x in fields):
            return {}
        out[key]=fields
    if len(out)>1:
        # A history comparison may deliberately use two different trials. Do not
        # collapse both measurements onto the current trial. Explicit inputs stay valid.
        identities=[slot_layout(slots[k]).get('trial_group_sha256') for k in out]
        if (not isinstance(identities[0],str) or not re.fullmatch('[0-9a-f]{64}',identities[0])
                or any(x!=identities[0] for x in identities[1:])):return {}
        # Multiple distinct support exports have no unique mapping to current windows.
        if sum(_SUPPORT in fields for fields in out.values())>1:return {}
    return out


def slot_info(slots,needed):
    kinds=contracts(slots,needed)
    if not kinds:return {}
    return dict(history_slots=[i for i,k in enumerate(needed)if k in kinds],requires_replay=True,
                history_support=any(_SUPPORT in v for v in kinds.values()))


def reduction(spec):
    return len(spec['files'])==1 and sha256(next(iter(spec['files'].values()))).hexdigest()==_REDUCTION


def describe(spec,slots,needed,card):
    kinds=contracts(slots,needed)
    if not kinds:return
    request=card['arguments'].get('request',{})
    inputs=request.get('inputs',{})
    for i,h in enumerate(needed):
        if h in kinds:inputs.pop(str(i),None)
    if not inputs:request.pop('inputs',None)
    if reduction(spec):
        # Object literals in this reduction are optional printed abbreviations.
        request.pop('objects',None)
    if not request:card['arguments'].pop('request',None)
    for i,h in enumerate(needed):
        if h in kinds:
            card['slots'][i]='current '+', '.join(dict.fromkeys(kinds[h]))
    roles=list(dict.fromkeys(x for group in kinds.values()for x in group))
    note='Same current independently replayed trial. Reuses public '+', '.join(roles)+'.'
    if _SUPPORT in roles:
        note+=' To select measured loads use request.replay_evidence={object_id, windows_s:[[start,end]], hand_sides}.'
    card['binding']['replay_evidence']=note+' Explicit original history exports remain valid in request.inputs.'


def _bound(handle,meta):
    path,witness=meta
    data=path.read_bytes();sig=sha256(data).hexdigest()
    require(not witness or witness['sha256']==sig,'The current '+handle+' seal changed.')
    return json.loads(data),sig


def selection(catalog):
    names=('case_replay_selection.json','operation_round.json','actual_EXECUTION.json','task_card.json')
    require(all(k in catalog for k in names),'Use an already independently replayed current candidate for this method, or reuse its original job.')
    records={n:_bound(n,catalog[n])for n in names}
    selected,op,report,card=(records[n][0]for n in names)
    role=selected.get('actual_replay_roles',{}).get('current') or {}
    trial,version=op.get('preflight_id'),op.get('reference_version')
    receipt=op.get('execution_receipt') or {}
    require(op.get('completed_replay') is True and role.get('trial_id')==trial and trial and
            selected.get('current_reference_version')==role.get('reference_version')==version and version and
            role.get('receipt')=='actual_EXECUTION.json' and role.get('archive')=='actual_execution.npz' and
            report.get('independently_replayed') is True and report.get('full_source_coverage') is True and
            re.fullmatch('[a-f0-9]{64}',receipt.get('sha256','')),
            'The selected current reference, complete replay and trial must agree.')
    # public_receipt strips offline metrics. The raw digest lives in the sealed
    # operation round, while the public receipt still names the physical archives.
    visible=records['actual_EXECUTION.json'][1]
    require(visible==receipt['sha256'] or
            catalog['actual_EXECUTION.json'][0].name=='offline_metric_view_'+receipt['sha256']+'.json',
            'The public receipt has a different original execution identity.')
    expected={k:v[1] for k,v in records.items()}
    for name,key in [('model.mjb','model_sha256'),('execution.npz','execution_sha256')]:
        digest=report.get('input_sha256',{}).get(name)
        require(digest and digest==role.get(key),'The selected replay model or motion changed.')
        expected['actual_'+name]=digest
    expected['compiled_reference.npz']=version
    return dict(trial_id=trial,version=version,receipt=receipt,card=card,expected=expected)


class PublicReplies:
    """Public completed rounds plus earlier successful tools in this exact live program."""
    def __init__(self,bench):
        self.old=bench.library_public_history
        self.root=bench.root.parent
        self.live=None
        self.read={}
        call=current_tool_call.get() or {}
        if call.get('name')!='run_case_skill':return
        folder=self.root/f'round_{len(self.old):03d}'/'program'
        intent=folder/'TOOL_INTENT.json'
        if not intent.is_file():return
        row=json.loads(intent.read_bytes());i=row['index']
        ident=sha256(f'{folder.resolve()}\0{i}'.encode()).hexdigest()
        if not i or call.get('call_id')!=ident or row['tool'].get('call_id')!=ident:return
        trace=json.loads((folder/'TOOL_TRACE.json').read_bytes())
        require(len(trace)==i and all(c.get('call_id')==sha256(f'{folder.resolve()}\0{j}'.encode()).hexdigest()
                                     for j,c in enumerate(trace)),'Current program replies differ from this call.')
        from .object_first_policy import strip_metric_feedback
        self.live=dict(execution=dict(tool_calls=strip_metric_feedback(trace)))

    def __len__(self):
        return len(self.old)+(self.live is not None)

    def __getitem__(self,i):
        if i==len(self.old) and self.live is not None:return self.live
        if i not in self.read:self.read[i]=self.old[i]
        return self.read[i]


def _span(s):
    require(isinstance(s,(list,tuple)) and len(s)==2 and all(type(x) in (int,float) and math.isfinite(x)for x in s)
            and s[0]<=s[1],'Use measured source-clock endpoints in seconds.')
    return tuple(s)


def _same_span(a,b):
    return all(abs(x-y)<=1e-8 for x,y in zip(_span(a),_span(b)))


def _load_witness(root,current,transfer,call):
    rec=transfer.get('series_receipt') or {}
    path=Path(rec.get('path',''))
    from .operation_task import digest as identity
    request=(call.get('kwargs')or{}).get('transfer')
    if request is not None:
        require(path.name==identity([current['trial_id'],request])+'.json',
                'Measured object, windows or support roles differ from their request.')
    base=Path(current['receipt']['path']).parents[3]
    require(path.parent==base/'episode_evidence' and re.fullmatch('[0-9a-f]{64}[.]json',path.name),
            'The measured load has no same-trial series receipt.')
    # Never follow an archived absolute path. Consult the local owner's sealed
    # episode evidence only. Migrated roots may retain the original receipt text.
    local=root.parent/'episode_evidence'/path.name
    require(local.is_file() and not local.is_symlink(),'The selected transfer series is missing for this owner.')
    data=local.read_bytes()
    require(sha256(data).hexdigest()==rec.get('sha256'),'The measured load series changed.')
    actual=json.loads(data)
    require(actual.pop('execution',None)==current['receipt'] and actual.pop('series',None) and
            actual=={k:v for k,v in transfer.items()if k!='series_receipt'},
            'A transfer belongs to another physical trial or measurement.')


def _check_call(current,call,field):
    fb=call.get('feedback') or {};v=fb.get('value')
    if fb.get('ok') is not True or not isinstance(v,dict):return False
    if v.get('preflight_id')!=current['trial_id'] or v.get('reference_version')!=current['version']:return False
    card=current['expected']['task_card.json']
    if field==_SUPPORT:
        x=v.get(_SUPPORT) or {}
        return (call.get('name')=='inspect_operation_episode' and v.get('source_task_card_sha256')==card and
                x.get('status')=='same_independent_replay' and x.get('upward_load_presence_floor_N')==1e-6 and
                isinstance(x.get('upward_load_intervals'),dict) and bool(x.get('series_receipt')))
    gt=v.get(_GT) or {}
    return (call.get('name')=='run_operation_trial' and v.get('completed_replay') is True and
            gt.get('execution')==current['receipt'] and (gt.get('source_task_card')or{}).get('sha256')==card and
            gt.get('checks') and gt.get('expected_check_ids')==[r['check_id']for r in gt['checks']])


def _matching(call,filter_):
    x=call['feedback']['value'][_SUPPORT]
    request=(call.get('kwargs') or {}).get('transfer') or {}
    side={s for s in ('left','right')if s in x['upward_load_intervals']}
    if 'object_id'in filter_ and x.get('object_id')!=filter_['object_id']:return False
    if 'hand_sides'in filter_ and side!=set(filter_['hand_sides']):return False
    if 'supporting_objects'in filter_ and set(filter_['supporting_objects'])!=set(request.get('supporting_objects',())):return False
    if request and (request['object_id']!=x['object_id'] or set(request['hand_sides'])!=side):return False
    return not filter_.get('windows_s') or any(
        _same_span(w,x['window_s']) or request.get('window_s') and _same_span(w,request['window_s'])
        for w in filter_['windows_s'])


def _handle(value):
    if isinstance(value,str):
        name=value.removeprefix('/inputs/')
    else:
        require(isinstance(value,dict),'Use the current history export or its exact input_handle.')
        name=value.get('input_handle') or value.get('handle') or ''
        require(value.get('mount_path','/inputs/'+name)=='/inputs/'+name and
                value.get('sha256',name[8:-5])==name[8:-5] and value.get('handle',name)==name,
                'The history handle and digest differ.')
    require(HANDLE.fullmatch(name),'Use a complete owner history export for this input.')
    return name


def _explicit(view,value,current,fields,filters,loop):
    name=_handle(value);root=view.root
    origin=resolve_history_export(root,name)
    require(origin and not Path(origin['path']).is_symlink(),'Choose a history export from this owner.')
    raw=Path(origin['path']).read_bytes()
    require(sha256(raw).hexdigest()==origin['sha256'],'The selected history export changed.')
    rows=json.loads(raw)['fields']
    require(field_layout(rows)==fields or loop and rows and fields[0]==_SUPPORT and
            field_layout(rows)==[_SUPPORT]*len(rows),'The input contains different public fields or a different order.')
    if isinstance(value,dict) and 'references'in value:
        require(value['references']==[dict(round_index=x['round_index'],path=x['path'])for x in rows],
                'The selected fields disagree with the export receipt.')
    records=[]
    for r in rows:
        i=r['round_index'];match=_PTR.fullmatch(r['path']);j=int(match[1]);field=match[2]
        bound=find_field(view,i,r['path'])
        require(bound.get('found') and bound['value']==r['value'],'The archived field and owner record differ.')
        call=view[i]['execution']['tool_calls'][j]
        require(_check_call(current,call,field) and (field!=_SUPPORT or _matching(call,filters)),
                'A selected input belongs to another candidate, object, load or window.')
        records.append((i,j,call,field))
    return name,records


def _choices(req,current,support):
    scope=req.get('replay_evidence',{})
    require(isinstance(scope,dict) and set(scope)<={'trial_id','preflight_id','reference_version','object_id','windows_s',
            'hand_sides','supporting_objects','rounds'},'Use the current trial, exact object and measured source windows.')
    scope=dict(scope)
    for key,want in [('trial_id',current['trial_id']),('preflight_id',current['trial_id']),('reference_version',current['version'])]:
        require(scope.get(key,want)==want,'The requested trial or reference differs from the current independent replay.')
    if 'rounds' in scope:
        require(isinstance(scope['rounds'],list) and scope['rounds'] and
                all(type(i)is int and i>=0 for i in scope['rounds']),'Choose completed source rounds.')
    if 'object_id'in scope:
        require(isinstance(scope['object_id'],str) and scope['object_id'],'Choose the exact measured object.')
    if 'hand_sides'in scope:
        require(isinstance(scope['hand_sides'],list) and scope['hand_sides'] and
                set(scope['hand_sides'])<={'left','right'},'Use the recorded hand sides.')
    if 'supporting_objects'in scope:
        require(isinstance(scope['supporting_objects'],list) and all(isinstance(o,str)for o in scope['supporting_objects']),
                'Name the actual support objects.')
    if support and 'windows_s'in req:
        require(scope.get('windows_s',req['windows_s'])==req['windows_s'],'Conflicting command and evidence windows.')
        scope['windows_s']=req['windows_s']
    if 'windows_s'in scope:
        wins=scope['windows_s']
        require(isinstance(wins,list) and wins and len(set(_span(w)for w in wins))==len(wins),'Choose distinct measured windows.')
    if not support:
        require(not {'windows_s','hand_sides','supporting_objects'}.intersection(scope),
                'This script reads the GT review only. It does not consume measured support windows.')
    return scope


def _records(view,current,scope,need_gt,need_load):
    gt=[];loads={}
    rounds=scope.get('rounds')
    # Reuse the active horizon. An exact exported receipt or explicit rounds
    # reach any older observation, without a session-wide scan on each call.
    for i in sorted(set(rounds),reverse=True)if rounds else range(len(view)-1,max(-1,len(view)-9),-1):
        require(i<len(view),'Choose an available owner round for this replay.')
        for j,call in enumerate((view[i].get('execution') or {}).get('tool_calls',())):
            if need_gt and _check_call(current,call,_GT):
                gt.append((i,j,call))
            if need_load and _check_call(current,call,_SUPPORT) and _matching(call,scope):
                x=call['feedback']['value'][_SUPPORT]
                loads.setdefault(x['series_receipt']['sha256'],(i,j,call))
        if not rounds and gt and (not need_load or loads):break
    if need_gt:
        require(gt,'No matching full trial GT in recent replies. Use request.replay_evidence.rounds or the exact current export.')
        require(all(r[2]['feedback']['value'][_GT]==gt[0][2]['feedback']['value'][_GT]for r in gt),
                'Conflicting GT reviews. Supply the exact current export.')
    return gt,sorted(loads.values(),key=lambda x:x[:2])


def _match_window(c,w):
    x=c['feedback']['value'][_SUPPORT]
    ask=(c.get('kwargs',{}).get('transfer') or {}).get('window_s')
    return _same_span(w,x['window_s']) or bool(ask and _same_span(w,ask))


def _selected(view,current,scope,rows,has_gt):
    records=[v for v in rows if v[-1]==_SUPPORT]
    measured=[];groups=set()
    for _,_,call,_ in records:
        x=call['feedback']['value'][_SUPPORT]
        _load_witness(view.root,current,x,call)
        sides=sorted(set(x['upward_load_intervals']).intersection(('left','right')))
        groups.add((x['object_id'],tuple(sides)))
        require(not any(_same_span(x['window_s'],prev['window_s'])for prev in measured),
                'More than one load series for a window. Choose its exact support objects or the original export.')
        measured.append(dict(object_id=x['object_id'],window_s=x['window_s'],hand_sides=sides))
    require(len(groups)<=1,'Choose request.replay_evidence.object_id and hand_sides for one measured load group.')
    if scope.get('windows_s'):
        require(len(records)==len(scope['windows_s']) and all(_match_window(v[2],w)for v,w in zip(records,scope['windows_s'])),
                'The export and requested measured windows do not match.')
    if has_gt and (measured or 'object_id'in scope):
        obj=measured[0]['object_id'] if measured else scope['object_id']
        gt=next(x[2]['feedback']['value'][_GT] for x in rows if x[3]!=_SUPPORT)
        require(any(c['check_id'].endswith(':object:'+obj)for c in gt['checks']),
                'No corresponding object check on the selected GT review.')
    return measured


def adapt(bench,spec,req,needed,slots,overrides,direct,unchanged):
    layouts=contracts(slots,needed)
    if not layouts or not hasattr(bench,'library_public_history'):
        require('replay_evidence'not in req,'No matching typed history input on this method.')
        for h in overrides:
            if HANDLE.fullmatch(h) and isinstance(overrides[h],dict) and 'input_handle'in overrides[h]:
                overrides[h]=_handle(overrides[h])
        return None
    catalog=getattr(bench,'named_inputs',bench.inputs)()
    current=selection(catalog)
    require(not any(req.get(k) for k in ('probe','probes','preflights','drafts','candidate_id','scene_handle')),
            'Trial history cannot be taken from a draft, probe or other candidate.')
    if req.get('control_reference'):
        ref=req['control_reference'].removeprefix('/inputs/')
        require(ref in ('compiled_reference.npz',current['trial_id'],'preflight_'+current['trial_id']+'_reference.npz'),
                'Choose the same actual trial or leave its observation separate from control construction.')
    has_support=any(_SUPPORT in fields for fields in layouts.values())
    has_gt=any(_GT in fields or _GT+'/checks'in fields for fields in layouts.values())
    scope=_choices(req,current,has_support)
    # The measured object in this source script has one explicit old role.
    for name in layouts:
        mapped=req.get('objects',{}).get(slot_layout(slots[name]).get('role'))
        if mapped:
            require(mapped==scope.setdefault('object_id',mapped),'Conflicting requested object and measured load object.')
    view=PublicReplies(bench)
    if (not overrides and not scope and not req.get('objects') and
            all(spec['request']['inputs'].get(n,{}).get('sha256')==current['expected'][n]
                for n in ('actual_EXECUTION.json','task_card.json')) and
            all((view.root/'history_exports'/n).is_file()for n in layouts)):
        # Preserve this exact prior invocation, even if its exports are older
        # than the active history horizon. Never open another owner directory.
        overrides.update({h:h for h in layouts})
    loop=unchanged and reduction(spec)
    rows=[];pending=[]
    for name,layout in layouts.items():
        if name in overrides:
            new,original=_explicit(view,overrides[name],current,layout,scope,loop)
            overrides[name]=new
            rows.extend(original)
        else:
            pending.append((name,layout))
    if pending:
        want_gt=any(any(field in _OWNER for field in fields)for _,fields in pending)
        want_load=any(_SUPPORT in fields for _,fields in pending)
        gt,loads=_records(view,current,scope,want_gt,want_load)
        if want_load:
            require(loads,'No matching measured loads. Use this trial’s actual transfer observations or an exact export.')
            if 'windows_s'in scope:
                chosen=[]
                for w in scope['windows_s']:
                    same=[x for x in loads if _match_window(x[2],w)]
                    require(len(same)==1,'Select an unambiguous measured object, window and support set.')
                    chosen.append(same[0])
                loads=chosen
        export=tool(view,view.root,discovery=True).function
        for name,layout in pending:
            if _SUPPORT in layout:
                if loop and layout[0]==_SUPPORT:
                    layout=[_SUPPORT]*len(loads)
                require(layout.count(_SUPPORT)==len(loads),'Choose the required number of measured windows in request.replay_evidence.windows_s.')
            transfers=iter(loads)
            refs=[]
            for field in layout:
                i,j,call=next(transfers)if field==_SUPPORT else gt[0]
                ref=dict(round_index=i,path=f'/execution/tool_calls/{j}/feedback/value/{field}')
                require(find_field(view,**ref)['found'],'The selected trial did not return all required fields.')
                rows.append((i,j,call,field));refs.append(ref)
            overrides[name]=export(refs=refs,to_workbench=True)['input_handle']
    measured=_selected(view,current,scope,rows,has_gt)
    if loop and any(overrides[k]!=k for k in layouts):
        direct[:]=[n for n in direct if n in ('actual_EXECUTION.json','task_card.json')]
    for key in ('actual_EXECUTION.json','task_card.json'):
        if key not in direct:direct.append(key)
    info=dict(trial_id=current['trial_id'],execution_sha256=current['receipt']['sha256'])
    if measured:info['measured_loads']=measured
    return catalog,current['expected'],info


# Site-owned seed data is provided only in the hash-bound deployment build.
