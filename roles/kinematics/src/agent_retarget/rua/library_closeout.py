"""Only the selecting stage owner can attest a method. Complete durability is mechanical."""
from contextlib import contextmanager
from contextvars import ContextVar
_applying=ContextVar('applying_completed_owner_turn',default=False)
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
import time
import jsonschema
from . import library_jobs as jobs, library_policy as policy, task_experience as te
from . import workbench_learning as wl, library_facets as ft
from .program import ToolFeedbackError, InfrastructureToolError
from .case_workbench import file_hash
from .library_catalog import check_owner_mode

RECEIPT='CASE_RETROSPECTIVE.json'
PENDING='CASE_RETROSPECTIVE_PENDING.json'
SELECTION='LIBRARY_OWNER_SELECTION.json'
def read(path):return json.loads(path.read_bytes())
def sha(v):return te.digest(te.canonical(v))
def write(path,data):
    body=te.canonical(data)+b'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.library-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb')as out:
            out.write(body);out.flush();os.fsync(out.fileno())
        os.replace(tmp,path)
        sync_directory(path.parent)
    finally:
        if os.path.isfile(tmp):os.unlink(tmp)

def sync_directory(folder):
    fd=os.open(folder,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def fields(schema):
    p=schema['properties']
    text=dict(type='string',minLength=1,maxLength=8000)
    p['confirmed_use']=dict(type='object',additionalProperties=False,required=[],
        properties=dict(use=text,observed=text,job=dict(type='string',pattern='^[a-f0-9]{24}$'),
          tool=text,round_index=dict(type='integer',minimum=0),tool_index=dict(type='integer',minimum=0),
          title=dict(type='string',minLength=1,maxLength=240),when=text,limit=text,tags=p['task_memory']['properties']['tags']))
    p['confirmed_use']['description']=('First use needs job or tool, title, when, use, observed, limit, and task tags. '
        'Use describes what a future owner can do with the current inputs. For a correction supply only the changed fields.')
    fields0=p['confirmed_use']['properties']
    fields0['scope']=dict(type='string',enum=['general','case'],description='general = reusable method, case = independently findable only as a case step.')
    fields0['method_tags']=fields0['tags']
    fields0['steps']=dict(type='array',items=dict(type='object',additionalProperties=False,
        properties={k:v for k,v in fields0.items()if k not in ('method_tags',)},
        oneOf=[dict(required=['job']),dict(required=['tool'])]),
        description='Optional other tested methods. Use job or tool, scope and optional tags/title/use/observed/limit for each. Inputs and links are automatic.')
    # The tool can resume a pending owner draft with only the missing fields.
    p['task_memory']['required']=[]
    schema['required']=[]
    limits=p['walkthrough']['properties']
    # An owner can describe one conclusion as a paragraph or ordered points.
    # Only prose changes representation. Artifact IDs, references and tags retain their schema.
    for key in ('problem','resolution','remaining_limits'):
        limits[key]=dict(oneOf=[limits[key],dict(type='array',items=text,maxItems=12,
                minItems=0 if key=='remaining_limits' else 1)])
    return schema

def signed_source(origin,root):
    identity=origin.get('source_id')
    if hasattr(te,'source_identity'):identity=te.source_identity(identity)
    candidates=re.findall(r'(?:/downstream/|__|/sources/)([a-f0-9]{20})(?=/|__|$)',str(root))
    if re.fullmatch(r'[a-f0-9]{20}',str(identity)):candidates.append(identity)
    if len(set(candidates))>1:raise ValueError('Source UID differs from the owner session.')
    return candidates[0] if candidates else identity or str(root.resolve())

def actual_tool(root,info,bench):
    name=info.get('tool','').strip()
    if not name or name in ('record_case_retrospective','write_case_skill','read_case_skill','read_history','read_operation_method',
                            'search_case_files','inspect_case_workspace','poll_case_command','run_case_command','run_case_skill',
                            'read_case_workbench_method','read_prelude_skill','read_history_evidence','write_case_file'):
        raise ValueError('Name the successful stage-specific operation or choose its completed code job.')
    if 'round_index' in info:indices=[info['round_index']]
    else:
        found=getattr(bench,'library_tool_rounds',lambda name:())(name)
        indices=found or sorted((int(p[6:]) for p in os.listdir(root)if p.startswith('round_')and p[6:].isdigit()),reverse=True)
    for i in indices:
        folder=root/f'round_{i:03d}'/'program'
        trace=folder/'TOOL_TRACE.json'
        if not trace.is_file():continue
        calls=read(trace)
        for idx,c in reversed(list(enumerate(calls))):
            if idx!=info.get('tool_index',idx) or c.get('name')!=name:continue
            if (c.get('feedback')or{}).get('ok') is not True:continue
            result=folder/'RESULT.json'
            if not result.is_file():continue
            rec=read(result).get('tool_calls',[])
            if idx>=len(rec) or rec[idx]['name']!=name or rec[idx].get('feedback',{}).get('ok') is not True:continue
            prior=rec[idx]
            if any(c.get(k)!=prior.get(k)for k in ('args','kwargs','feedback')):continue
            value=c['feedback'].get('value')
            if not isinstance(value,dict) or not value:continue
            if any(value.get(k)is False for k in ('success','passed','accepted','ok','verified','succeeded')):continue
            if str(value.get('status','')).casefold() in {'cancelled','failed','running','started','scheduled','invalid',
                'deferred','error','timeout','rejected','no_feasible_solution','unavailable','pending','blocked','in_progress'}:continue
            if value.get('error'):continue
            return dict(tool_name=name,round_index=i,tool_index=idx,trace_sha256=file_hash(trace),result_sha256=file_hash(result))
    raise ValueError('Choose a completed Job or a successful retained stage tool. An attempt is insufficient.')


_COMMAND_TOOLS=('run_case_command','poll_case_command','run_case_skill')

def trace_command(root,name,index,position):
    """Bind an explicitly designated tool occurrence to its own job, never the newest job."""
    if (name not in _COMMAND_TOOLS or type(index)!=int or type(position)!=int or min(index,position)<0):
        raise ValueError('Use the completed job ID or the exact retained command occurrence.')
    base=root/f'round_{index:03d}'/'program'
    trace=base/'TOOL_TRACE.json';result=base/'RESULT.json'
    if not trace.is_file() or not result.is_file() or base.resolve().parent.parent!=root.resolve():
        raise ValueError('Choose the completed Job from this owner.')
    calls=read(trace);executed=read(result).get('tool_calls',[])
    if position>=len(calls) or position>=len(executed):
        raise ValueError('Choose an actual owner command or Job.')
    call=calls[position];saved=executed[position]
    if call.get('name')!=name or any(call.get(k)!=saved.get(k) for k in ('name','call_id','args','kwargs','feedback')):
        raise ValueError('The command and retained tool result differ.')
    fb=call.get('feedback')or{};v=fb.get('value')
    if (fb.get('ok')is not True or not isinstance(v,dict) or v.get('status')not in ('running','completed')
       or not re.fullmatch('[0-9a-f]{24}',str(v.get('job',''))) or v.get('error')):
        raise ValueError('Select one successful workbench Job. An unexecuted command is not code.')
    job=v['job']
    if name=='poll_case_command':
        requested=(call.get('kwargs')or{}).get('job') or next(iter(call.get('args')or()),None)
        if requested!=job:raise ValueError('The command poll identified a different Job.')
    # An earlier running receipt only supplies the ID. reviewed() still requires
    # completion, sealed code, actual outputs and the original owner.
    return job,dict(round_index=index,tool_index=position,tool_name=name,
                    trace_sha256=file_hash(trace),result_sha256=file_hash(result))

def bind_commands(root,payload):
    def step(row):
        if row.get('tool') not in _COMMAND_TOOLS or row.get('job'):return row
        job,note=trace_command(root,row['tool'],row.get('round_index'),row.get('tool_index'))
        return dict({k:v for k,v in row.items() if k not in ('tool','round_index','tool_index')},job=job,command_trace=note)
    info=payload.get('confirmed_use') or {}
    result=step(info)
    if info.get('steps'):result=dict(result,steps=[step(it)for it in info['steps']])
    if result is not info:payload=dict(payload,confirmed_use=result)
    if payload.get('reusable'):
        rows=[]
        for row in payload['reusable']:
            ev=row.get('evidence') or {}
            if ev.get('tool_name')in _COMMAND_TOOLS and not row.get('job'):
                job,_=trace_command(root,ev['tool_name'],ev.get('round_index'),ev.get('tool_index'))
                row=dict({k:v for k,v in row.items()if k!='evidence'},job=job)
            rows.append(row)
        payload=dict(payload,reusable=rows)
    return payload

def reviewed(bench,job):
    request,scripts,receipt=bench.reviewed_command(job)
    path=bench.job(job)
    qb=(path/'REQUEST.json').read_bytes();rb=(path/'RESULT.json').read_bytes()
    result=json.loads(rb)
    if (json.loads(qb)!=request or te.digest(qb)!=receipt['request_sha256'] or te.digest(rb)!=receipt['result_sha256']
        or result.get('status')!='completed' or result.get('exit_code',0)!=0):
        raise ValueError('Use a completed workbench operation from this owner with the original sealed result.')
    sealed=result.get('artifact_sha256')or{}
    if 'no_feasible_solution.json'in sealed or (request.get('control_output') and request['control_output']not in sealed):
        raise ValueError('This Job had no usable control. Keep the limitation and choose the successful diagnostic or script.')
    if result.get('artifact_sha256'):
        for filename,expected in result['artifact_sha256'].items():
            p=wl.relative_path(path/'artifacts',filename)
            if not p.is_file()or file_hash(p)!=expected:raise ValueError('Use the intact output of '+job+'.')
    return request,scripts,receipt,result

def _counterexample(bench,job):
    """Retain a sealed, normal infeasibility finding. Never make it runnable."""
    folder=bench.job(job)
    path=folder/'RESULT.json'
    if not path.is_file():return
    raw=path.read_bytes()
    result=json.loads(raw)
    if result.get('status')!='no_feasible_solution':return
    name='no_feasible_solution.json'
    artifact=wl.relative_path(folder/'artifacts',name)
    request,_=bench.submitted_command_code(job)
    query=(folder/'REQUEST.json').read_bytes()
    control=request.get('control_output')
    if not artifact.is_file():raise ValueError('Missing sealed diagnostic for Job '+job+'.')
    packet=artifact.read_bytes()
    row=json.loads(packet)
    reason=row.get('reason') if isinstance(row,dict) else None
    note=result.get('no_feasible_solution') or {}
    if (result.get('exit_code')!=0 or result.get('error') or json.loads(query)!=request
            or result.get('artifact_sha256')!={name:te.digest(packet)}
            or not isinstance(reason,str) or not reason.strip() or row.get('status')!=result['status']
            or not row.get('counterexample') or row.get('edits')
            or note.get('artifact')!=name or note.get('reason')!=reason[:500]
            or control and wl.relative_path(folder/'artifacts',control).exists()):
        raise ValueError('The sealed no-feasible result differs from Job '+job+'.')
    return dict(job=job,status=result['status'],reason=reason[:500],artifact=name,
                request_sha256=te.digest(query),result_sha256=te.digest(raw),artifact_sha256=te.digest(packet))

def record_read(home,ref,kind):
    ident=ref['id']
    if not re.fullmatch('task-'+kind+':[a-f0-9]{24}',ident):raise ValueError('Invalid task record identifier')
    path=home/(kind+'s')/(ident.split(':')[1]+'.json')
    data=te._read_record(path,kind)
    if ref.get('sha256') and file_hash(path)!=ref['sha256']:raise ValueError('Stored Library receipt changed.')
    return data

def check_record(home,result):
    if result['status']!='recorded' or result.get('protocol')!=policy.VERSION:return False
    case=record_read(home,result['task_experience'],'case')
    orig=case['origin']
    check_owner_mode(home,orig)
    if not orig.get('confirmed_use') or orig.get('confirmed_use')!=result['confirmed_use']:raise ValueError('Missing original owner confirmation.')
    if not result['task_guides']:raise ValueError('Missing family guide.')
    items=orig.get('method_index')
    if (orig.get('owner_session')!=result['owner_session'] or orig.get('terminal_sha256')!=result['terminal_sha256']
        or orig.get('family_key')!=result['family_key'] or orig.get('reuse_entry')!=result['reuse_entry']
        or (not result['skills'] and not items) or {t['id']for t in result['task_codes']}!=set(orig.get('task_code_ids',[]))):
        raise ValueError('Missing or inconsistent owner, guide, method or code links.')
    proof=result['walkthrough'];file=Path(proof['path'])
    if (file.parent.resolve()!=Path(result['owner_session']).resolve() or file_hash(file)!=proof['sha256']
        or any(read(file).get(k)!=v for k,v in case['walkthrough'].items())):
        raise ValueError('Walkthrough and original owner receipt differ.')
    tx=orig['family_tx'];note=read(home/'.owners'/(tx+'.json'))
    if (note['case']!=result['task_experience'] or note['transaction']!=tx or note['guide']not in result['task_guides']
        or note['family_key']!=orig['family_key']):
        raise ValueError('Owner confirmation not committed in this family.')
    if len(case['task']['tags'])>policy.MAX_TAGS:raise ValueError('Too many indexed tags.')
    identity=policy.family(case['task']['tags'],orig)
    if identity[0]!=orig['family_key']:raise ValueError('The original task identity changed.')
    if orig.get('supersedes_case') and identity!=policy.family(case['task']['tags'],dict(orig,supersedes_case=None)):
        if not _strong_store(home):raise ValueError('Missing original strong partition.')
        previous=record_read(home,{'id':orig['supersedes_case']},'case')
        _strong_owner(home,identity,previous['origin']['family_tx'],previous['id'])
    for g in result['task_guides']:
        guide=record_read(home,g,'guide')
        if case['id'] not in guide['guide']['case_ids'] or guide['origin']['family_key']!=orig['family_key']:
            raise ValueError('The guide and its task are not linked.')
    confirmed=orig['confirmed_use']
    steps=[confirmed,*confirmed.get('steps',[])]
    verified={s['job']:s for s in steps if 'job'in s}
    item_map={v['name']:v for v in items or ()}
    if items is not None:
        expected={r['name']for r in result['skills']}|set(orig.get('task_code_ids',[]))
        if not items or (set(item_map)!=expected|{k for k in item_map if k.startswith('case-operation:')}
             or len(items)!=len(item_map) or any(not v.get('tags') or v.get('scope')not in ('case','general') for v in items)):
            raise ValueError('Missing step or conflicting method links in this family.')
        for n,step in enumerate(steps):
            if 'command_trace' in step:
                proof=step['command_trace']
                job,seen=trace_command(Path(result['owner_session']),proof['tool_name'],proof['round_index'],proof['tool_index'])
                if seen!=proof or job!=step['job']:raise ValueError('The original workbench command changed.')
            if 'verified_tool' in step:
                p=step['verified_tool']
                path=Path(result['owner_session'])/f"round_{p['round_index']:03d}"/'program'
                if (file_hash(path/'TOOL_TRACE.json')!=p['trace_sha256'] or file_hash(path/'RESULT.json')!=p['result_sha256']
                    or not any(r.get('tool')==p['tool_name'] and r.get('tool_id')==_op_key(p) for r in items)):
                    raise ValueError('Missing or altered stage tool confirmation.')
            rows=[r for r in items if (r.get('job')==step['job'] if 'job'in step else r.get('tool_id')==_op_key(step['verified_tool']))]
            if not rows or any(r['scope']!=step['scope'] for r in rows if 'scope' in step):
                raise ValueError('The requested method scope was not preserved.')
        if any(r['scope']!='general'for k,r in item_map.items()if k.startswith('workbench:')):
            raise ValueError('Private step published as a shared method.')
    if not set(result.get('selected_kinematic_skills',()))<={r['name'] for r in result['skills']}:
        raise ValueError('A saved kinematic method did not reach the published stage Library.')
    for code in result['task_codes']:
        row=record_read(home,code,'code')
        idx=home/'code-index'/te.digest(str(row['source_id']).encode())[:24]/(code['id'].split(':')[1]+'.json')
        linked=read(idx)
        if linked.get('id')!=code['id'] or linked['job']!=row['job']:raise ValueError('The script index did not match the original Job.')
        spec=jobs.load_code(code['id'],home)
        if not jobs.paths(spec['files'])[0]:raise ValueError('Cannot materialize task code.')
        cited=verified.get(row['job'])
        if cited and any(spec['receipt'].get(k)!=cited[k] for k in ('request_sha256','result_sha256')):
            raise ValueError('Step request/result identity mismatch.')
        if items and (item_map[code['id']]['key']!=ft.signature(spec) or item_map[code['id']].get('job')!=row['job']):
            raise ValueError('Code link differs from the original invocation.')
        if code['id']==result['reuse_entry'].get('arguments',{}).get('name') and (
                row['job']!=confirmed.get('job') or not same_entry(manifest(code['id'],spec),result['reuse_entry'])):
            raise ValueError('Wrong primary case step.')
    for skill in result['skills']:
        folder=home.parent/'workbench-skills'/skill['name'].split(':',1)[1]
        val=read(folder/'PROVENANCE.json')
        wl._promotion_files(folder,val)
        if skill['skill_sha256']!=val['skill_sha256'] or val['id']!=folder.name:raise ValueError('Method provenance mismatch.')
        if val.get('source_job',{}).get('tool_evidence'):
            proof=val['source_job']['tool_evidence']
            if not file_hash(Path(proof['trace']['path']))==proof['trace']['sha256']:raise ValueError('Changed procedural evidence.')
        if val.get('source_job',{}).get('job'):
            spec=jobs.from_skill(skill['name'],(folder,val))
            if not spec or not jobs.paths(spec['files'])[0]:raise ValueError('Method code not mounted.')
            if items and (ft.signature(spec)!=item_map[skill['name']]['key'] or spec['receipt']['job']!=item_map[skill['name']].get('job')):
                raise ValueError('Shared method is not bound to the confirmed code.')
            if skill['name']==result['reuse_entry'].get('arguments',{}).get('name'):
                if (spec['receipt']['job']!=orig['confirmed_use'].get('job') or
                    any(spec['receipt'].get(k)!=orig['confirmed_use'].get(k)for k in ('request_sha256','result_sha256'))):
                    raise ValueError('Method is not bound to the attested Job.')
                if not same_entry(manifest(skill['name'],spec),result['reuse_entry']):raise ValueError('Published invocation changed.')
    return True

def check(root,terminal):
    path=root/RECEIPT
    if not path.is_file():return False
    r=read(path)
    if not (r.get('protocol')==policy.VERSION and r.get('owner_session')==str(root.resolve())
        and r.get('terminal_sha256')==sha(terminal) and r.get('status')=='recorded'):return False
    return check_record(te.root_path(),r)

def manifest(name,spec):
    call=jobs.offer(spec,brief=True);call['arguments']['name']=name
    return call

def same_entry(expected,submitted):
    # Human-readable hints evolve. Never loosen the literal invocation or returned output identity.
    return {k:v for k,v in expected.items()if k!='binding'}=={k:v for k,v in submitted.items()if k!='binding'}

def _op_key(obj):
    return sha([obj[k]for k in ('tool_name','round_index','tool_index')])[:24]

def details(root):
    p=root/PENDING
    if not p.is_file():return {}
    r=read(p);gaps=r.get('missing',[])
    payload=r.get('payload') or {}
    task=payload.get('task_memory') or {}
    info=payload.get('confirmed_use') or {}
    keys=[*task.get('code_jobs',()), *(item.get('job') for item in payload.get('reusable',()) if isinstance(item,dict)),
          info.get('job'), *(item.get('job') for item in info.get('steps',()) if isinstance(item,dict))]
    retained=list(dict.fromkeys(v for v in keys if isinstance(v,str) and re.fullmatch('[a-f0-9]{24}',v)))
    ready=dict(r.get('ready_use') or {})
    if ready.get('diagnostic_only'):
        retained=[job for job in retained if job not in ready['diagnostic_only']]
    if retained:ready.update(submitted_jobs=retained)
    return dict(pending_fields=sorted(payload),needed=gaps,ready_use=ready,
                correction='Submit just the missing or corrected fields in record_case_retrospective. The same selected result, tested jobs and your prior fields are retained.')

def active(path):
    if not path.is_file():return {}
    data=read(path)
    if not data.get('case') or not data.get('guide'):raise ValueError('Family head incomplete.')
    return data

def _strong_store(home):
    if (not home or home.parent.name!='strong' or os.getenv('DEX_RUA_KINEMATIC_LIBRARY')!='strong'
            or not (home.parent/'LIBRARY_STAGE.json').is_file()):return False
    from .library_index import check_home
    check_home(home)
    return True

def _strong_owner(home,identity,tx,cid):
    from .library_catalog import _entry
    if not re.fullmatch('[0-9a-f]{64}',tx):raise ValueError('Invalid prior transaction.')
    previous,_,_=_entry(home,tx)
    policy.normalize(previous['task']['tags'],'reference.kinematics','strong')
    author=previous['origin']
    if (previous['id']!=cid or author.get('author')!='original_stage_owner'
            or author.get('input_mode')not in (None,'strong') or not author.get('confirmed_use')
            or (author['family_key'],author['scope'])!=identity
            or policy.family(previous['task']['tags'],author)!=identity):
        raise ValueError('Different kinematic source task or owner.')

def _retained_family(key,keys):
    # Only a confirmed family in this exact installed strong partition is
    # eligible. Never infer mode from similar labels or an uncommitted case.
    previous=policy.strong_predecessor_key(keys)
    if previous is None:return key,keys
    home=te.root_path()
    if not _strong_store(home):return key,keys
    head=home/'.families'/(key+'.json')
    other=head.with_name(previous[0]+'.json')
    if (head.is_file() or head.with_suffix('.prepared').is_file()
            or not (other.is_file() or other.with_suffix('.prepared').is_file())):return key,keys
    with lock(other.with_suffix('.lock')):
        try:
            _reconcile(home,other)
            prior=active(other)
            tx=prior['transaction']
            _strong_owner(home,previous,tx,prior['case']['id'])
            if read(home/'.owners'/(tx+'.json'))!=prior:
                raise ValueError('Retained family differs from its committed owner.')
        except (KeyError,TypeError,ValueError) as error:
            raise InfrastructureToolError('Cannot verify the retained strong family.') from error
        return previous

@contextmanager
def _family_lock(home,head,origin):
    check_owner_mode(home,origin)
    # Two simultaneous first writes may both have normalized against an empty store.
    # Order the existing locks, then retry only the save if the other key won.
    from contextlib import ExitStack
    other=policy.strong_predecessor_key(origin.get('scope') or {})
    alternate=head.with_name(other[0]+'.json') if other and _strong_store(home) else None
    with ExitStack() as held:
        for path in sorted({head,alternate} if alternate else {head}):
            held.enter_context(lock(path.with_suffix('.lock')))
        if (alternate and not head.is_file() and not head.with_suffix('.prepared').is_file()
                and (alternate.is_file() or alternate.with_suffix('.prepared').is_file())):
            raise BlockingIOError('The exact source family changed during publication.')
        yield

def normalized(root,origin,task,info):
    raw=task.get('tags',())
    policy.normalize(raw,origin['stage'],origin.get('input_mode') or os.getenv('DEX_RUA_KINEMATIC_LIBRARY'))
    base=policy.scoped(raw,origin,notes='\n'.join(str(task.get(k,''))for k in ('title','scenario','takeaway','fast_path')))
    if origin.get('input_mode')=='weak' and not origin.get('source_id'):
        raise ValueError('The source identity is missing for this owner.')
    original=policy.family(base,origin)
    scope,keys=_retained_family(*original)
    if scope!=original[0]:policy.normalize(raw,origin['stage'],'strong')
    hidden={ (t['facet'],t['value'])for t in policy.normalize(raw)}-{(t['facet'],t['value'])for t in base}
    if hidden:origin=dict(origin,retained_unindexed_labels=[dict(facet=k,value=v)for k,v in sorted(hidden)])
    return dict(task,tags=base),dict(origin,family_key=scope,scope=keys)

def compact_task(info):
    # Exact owner-supplied facts, no automatic judgements or invented claims.
    if not all(isinstance(info.get(k),str) and info[k].strip() for k in ('title','when','observed','use','limit')):
        raise ValueError('Provide confirmed_use with title, when, observed, use, limit, tags and job (or tool). Or use task_memory and confirm the use.')
    return dict(title=info['title'],scenario=info['when'],takeaway=info['use'],breakthroughs=[info['observed']],
                fast_path=[info['use']],avoid=[info['limit']],tags=info.get('tags',[]))

def prepare(bench,terminal,origin,payload,*,ready=None):
    root=bench.root.parent
    uid=signed_source(origin,root)
    origin=dict(origin,source_id=uid,owner_session=str(root.resolve()),terminal_sha256=sha(terminal),author='original_stage_owner')
    info=payload.get('confirmed_use')or{}
    summary=(payload.get('summary')or'').strip()
    proofs={}
    if (not payload.get('task_memory') and info.get('scope')=='case'
            and 'when' not in info and info.get('job') and not info.get('tool')):
        # The author already specified the exact case and use. Only the owner's
        # original reason for this sealed job may supply its local context.
        source=proofs[info['job']]=reviewed(bench,info['job'])
        why=source[0].get('reason')
        if (isinstance(why,str) and why.strip() and not re.search(
                r'(?:^|\s)/(?:mnt|Users|home|tmp|var|root|private)/|https?://|<private-artifact>',why)):
            info=dict(info,when=why)
            origin['scenario_from_job']=dict(job=info['job'],request_sha256=source[2]['request_sha256'])
    task=payload.get('task_memory')or compact_task(info)
    if not summary:summary=task.get('takeaway','').strip()
    if not task or not summary:raise ValueError('Add your task_memory with the tested fast path.')
    task,origin=normalized(root,origin,task,info)
    try:jsonschema.validate(task,te.schema()[0])
    except jsonschema.ValidationError as exc:raise ValueError(str(exc.message)[:300])from exc
    if info.get('job') and info.get('tool'):raise ValueError('Select the Job or the role tool for the primary method.')
    if not task['fast_path']or not any(x.strip()for x in task['fast_path']):raise ValueError('Give the usable fast_path from this task.')
    extra=info.get('steps',[])
    tested=list(dict.fromkeys([*task.get('code_jobs',[]),*(r['job']for r in payload.get('reusable',[])if 'job'in r),
                           *(r['job']for r in extra if 'job'in r)]))
    if info.get('job') and info['job']not in tested:tested.append(info['job'])
    # A task list may include the owner's negative experiments. A primary
    # method, explicit step or shared Skill must still be a successful Job.
    named={row.get('job') for row in (info,*extra,*payload.get('reusable',()))}
    negative=[]
    for job in tested:
        if job in proofs:continue
        try:proofs[job]=reviewed(bench,job)
        except ToolFeedbackError:
            note=_counterexample(bench,job)
            if not note:raise
            if job in named:
                raise ValueError('Job '+job+' found no feasible solution. Keep it only in task_memory.code_jobs as a counterexample.')
            negative.append(note)
    if negative:
        origin.update(diagnostic_jobs=negative,submitted_code_jobs=task['code_jobs'])
        task=dict(task,code_jobs=[job for job in task['code_jobs'] if job in proofs])
        tested=[job for job in tested if job in proofs]
        if ready is not None:ready['diagnostic_only']=[r['job'] for r in negative]
    if not all(isinstance(info.get(k),str) and info[k].strip()for k in ('use','observed')):
        fields='confirmed_use.use and confirmed_use.observed'
        if len(tested)>1 and not info.get('job') and not info.get('tool'):
            fields+=', plus confirmed_use.job for your selected starting script'
        raise ValueError('Supply '+fields+' from this stage owner. Retained fields stay bound.')
    selected=info.get('job') or (tested[0] if len(tested)==1 and not info.get('tool') else None)
    if selected:
        proof=proofs[selected][2]
        info=dict(info,job=selected,request_sha256=proof['request_sha256'],result_sha256=proof['result_sha256'])
    else:
        if tested and not info.get('tool'):raise ValueError('Use confirmed_use.job to select the tested starting script.')
        evidence=actual_tool(root,info,bench)
        info=dict(info,verified_tool=evidence)
    # The original owner's single confirmation covers the selected independently usable steps.
    checked=[];used={info.get('job')} if selected else set()
    for item in extra:
        step=dict(item)
        if step.get('job'):
            if step['job']in used:raise ValueError('List a tested Job once, with all its useful tags.')
            used.add(step['job'])
            proof=proofs[step['job']][2]
            step.update(request_sha256=proof['request_sha256'],result_sha256=proof['result_sha256'])
        else:step['verified_tool']=actual_tool(root,step,bench)
        checked.append(step)
    if checked:info=dict(info,steps=checked)
    origin.update(confirmed_use=info)
    walk=payload.get('walkthrough')
    if not walk:
        walk=dict(problem=task['scenario'],obstacles_and_attempts=task['avoid'],resolution=task['takeaway'],
                  remaining_limits='\n'.join(task['avoid']) or 'Scope restricted to the tested task and evidence.',
                  evidence=[*tested,info['observed']])
    else:
        walk=dict(walk)
        for key in ('problem','resolution','remaining_limits'):
            if isinstance(walk[key],list):walk[key]='\n'.join(walk[key])
            if len(walk[key])>8000 or (key!='remaining_limits' and not walk[key].strip()):
                raise ValueError('Use one to 8000 characters of original text for walkthrough.'+key+'.')
    if not walk['remaining_limits'].strip():walk=dict(walk,remaining_limits='Scope restricted to the tested task and evidence.')
    return dict(task=task,origin=origin,walk=walk,summary=summary,proofs=proofs)


def _link(home,ref,kind,origin):
    row=record_read(home,ref,kind)
    if row['origin'].get('family_key')!=origin['family_key']:raise ValueError('Unrelated family reference.')
    return row

def _provisional(home,name):
    if re.fullmatch(r'task-code:[0-9a-f]{24}',name):
        return home/'codes'/('.'+name[10:]+'.pending')
    if re.fullmatch(r'workbench:[A-Za-z0-9_-][A-Za-z0-9_.-]*',name):
        return home.parent/'workbench-skills'/name[10:]/'.pending'
    raise ValueError('Unexpected method address.')

def method_visible(home,name):
    # Only a newly published address can have this temporary directory.
    # Historical names require no catalog scan or owner reconstruction.
    marker=_provisional(home,name)
    try:
        marker.lstat()
        if marker.is_symlink():return False
        claims=os.listdir(marker)
    except FileNotFoundError:return True
    from .library_catalog import _entry
    for tx in claims:
        if not re.fullmatch('[a-f0-9]{64}',tx):continue
        try:case,_,methods=_entry(home,tx)
        except (OSError,KeyError,ValueError,TypeError,IndexError,AttributeError):continue
        if name in methods or name in case['origin'].get('task_code_ids',()):return True
    # The commit may have completed during this lookup.
    return not marker.exists()

def install_code(home,name,tmp,path,staging):
    # Serialize only a first installation. A later identical save must never
    # move the first owner's committed Code behind a new publication.
    with lock(home/'.install-code.lock'):
        if path.is_file():
            if path.read_bytes()!=Path(tmp).read_bytes():raise ValueError('Task record identity differs')
            return
        if staging:
            _provisional(home,name).mkdir(exist_ok=True)
            sync_directory(path.parent)
        os.replace(tmp,path)

def _commit_entry(home,case,entry):
    # Each concurrent claimant registers its own transaction. The existing
    # verified .owners note remains the single publication boundary.
    tx=entry['transaction']
    names=[*case['origin'].get('task_code_ids',()),*(s['name']for s in case['skills'] if s['name'].startswith('workbench:'))]
    markers=[]
    for name in dict.fromkeys(names):
        marker=_provisional(home,name)
        try:
            (marker/tx).touch()
            sync_directory(marker)
        except FileNotFoundError:continue
        markers.append(marker)
    write(home/'.owners'/(tx+'.json'),entry)
    for marker in markers:
        done=marker.with_name(marker.name+'.'+tx+'.committed')
        try:marker.rename(done)
        except FileNotFoundError:continue
        sync_directory(marker.parent)
        import shutil
        shutil.rmtree(done,ignore_errors=True)

def _reconcile(home,head):
    # Repair an interrupted pointer replacement before any later writer takes this key.
    journal=head.with_suffix('.prepared')
    if not journal.is_file():return
    tx=read(journal)
    case=record_read(home,tx['case'],'case')
    check_owner_mode(home,case['origin'])
    if case['origin'].get('family_key')!=head.stem or tx['guide_body']['origin']!=case['origin'] or case['id']not in tx['guide_body']['guide']['case_ids']:
        raise ValueError('Interrupted case and guide identities differ.')
    if any(len(t['tags'])>policy.MAX_TAGS for t in (case['task'],tx['guide_body']['guide'])):
        raise ValueError('Unexpected Library tag overflow.')
    guide=te._write(home,'guide',tx['guide_body'])
    record_read(home,guide,'guide')
    entry=dict(case=tx['case'],guide=guide,family_key=case['origin']['family_key'],transaction=case['origin']['family_tx'])
    if head.stem!=entry['family_key']:raise ValueError('Unexpected family pointer.')
    write(head,entry)
    _commit_entry(home,case,entry)
    journal.unlink()
    sync_directory(head.parent)

def store_family(home,task,walk,summary,origin,skills,updates):
    head=home/'.families'/(origin['family_key']+'.json')
    tx=origin['family_tx'];note=home/'.owners'/(tx+'.json')
    with _family_lock(home,head,origin):
        _reconcile(home,head)
        if note.is_file():return read(note)
        old=active(head)
        # Compare with the actual stage catalog under the existing task lock;
        # no new owner protocol and no change to previous Job identities.
        from .library_index import compare_submission
        report=compare_submission(home,origin,old)
        older=[]
        if old:
            prior=_link(home,old['guide'],'guide',origin)
            _link(home,old['case'],'case',origin)
            origin=dict(origin,supersedes_case=old['case']['id'])
            older=[prior['id']]
        preferred=[r['name']for r in skills]
        guide=dict(title=task['title'],tags=ft.guide_tags(task,origin),what_changed=task['takeaway'],fast_path=task['fast_path'],
                   limits=walk['remaining_limits'],scenario=task['scenario'],search_aliases=task.get('search_aliases',[]))
        retired={};examples=[]
        for g in updates:
            # Previously optional owner syntheses are supported, but cannot silently
            # retire a different stage, opposite direction or unlike family.
            for ref in g.get('supersedes',[]):
                if ref in older:continue
                prior=record_read(home,dict(id=ref),'guide')
                key=prior.get('origin',{}).get('family_key')
                if not key:
                    src=prior.get('origin',{})
                    if src.get('stage')!=origin['stage']:raise ValueError('Unverified legacy family; keep the original Guide.')
                    key,_=policy.family(policy.normalize(prior['guide']['tags']),src)
                if key!=origin['family_key']:raise ValueError('Cannot supersede an unrelated Guide.')
                older.append(ref)
            for ref in g.get('case_ids',()):
                if ref!='current':
                    record_read(home,dict(id=ref),'case');examples.append(ref)
            for method in [*g.get('preferred_methods',[]),*(x['method']for x in g.get('retired_for_this_family',[]))]:
                valid=jobs.exact(method) if method.startswith('workbench:') else False
                if not valid and origin['stage']=='reference.scene_completion':
                    from .prelude_skill_library import LOCAL, SEED
                    valid=method in {SEED['id'],*(x['id']for x in read(LOCAL/'index.json'))}
                if not valid:raise ValueError('Unknown scoped method. Omit IDs for automatic linking.')
            preferred.extend(g.get('preferred_methods',[]))
            retired.update({r['method']:r for r in g.get('retired_for_this_family',[])})
            if g.get('tags'):guide['tags']=ft.guide_tags(task,origin,g['tags'])
            for key in ('title','scenario','limits','what_changed','fast_path','search_aliases'):
                if g.get(key):guide[key]=g[key]
        if set(preferred)&retired.keys():raise ValueError('A method cannot be preferred and retired together.')
        case=te.publish_case(home,task=task,walkthrough=walk,summary=summary,skills=skills,origin=origin)
        record_read(home,case,'case')
        guide.update(case_ids=list(dict.fromkeys([case['id'],*examples])),supersedes=list(dict.fromkeys(older)),
                     preferred_methods=list(dict.fromkeys(preferred)),retired_for_this_family=list(retired.values()))
        # A short redo intent is sufficient: replay only immutable writes, never the owner's program.
        write(head.with_suffix('.prepared'),dict(case=case,guide_body=dict(guide=guide,origin=origin,library_update=report)))
        _reconcile(home,head)
        return read(note)

def inputs_from_jobs(method,spec,code_specs,proofs,methods):
    """Bind separately reusable components by the exact receipt, never by output names alone."""
    text,_,slots,_=jobs.components(spec)
    names=jobs.artifact_slots(slots,text)
    if not names:return
    method['external_slots']=len(names)
    if jobs.ROLE=='reference.scene_completion':
        method['external_slots']-=sum(bool(slots[n].get('_scene_source')) for n in names)
    feeds=[]
    for i,name in enumerate(names):
        src=slots[name]
        if src.get('_scene_source'):continue
        job=src.get('origin_job')
        artifact=src.get('origin_artifact')
        if not job or job==method['job'] or job not in code_specs or job not in proofs:continue
        _,_,receipt,result=proofs[job]
        if (receipt['request_sha256']!=src.get('origin_request_sha256')
                or receipt['result_sha256']!=src.get('origin_result_sha256')
                or not artifact or not src.get('sha256')
                or (result.get('artifact_sha256') or {}).get(artifact)!=src['sha256']
                or ft.signature(code_specs[job])==method['key']):continue
        feeds.append(dict(slot=i,via=(methods.get(job) or [code_specs[job]['id']])[0],artifact=artifact))
    if feeds:method['feeds']=feeds

def _kinematic_selections(bench, proofs, private, promoted):
    """Fold write_case_skill selections into this owner's existing durable publication."""
    path=bench.root.parent/'CASE_SKILLS.json'
    if not path.is_file():return {}
    by_job={};handled={r['job']for r in promoted if r.get('job')}
    for name,versions in read(path).items():
        if not versions or not versions[-1].get('publish_after_acceptance'):continue
        declaration=versions[-1];receipt=declaration['command'];job=receipt['job']
        if job in private:continue
        if job not in proofs:proofs[job]=reviewed(bench,job)
        if proofs[job][2]!=receipt:
            raise ValueError('The saved method '+name+' no longer matches its tested job '+job+'.')
        if job in by_job:continue
        if not re.fullmatch('[a-z0-9][a-z0-9-]{1,79}',name):raise ValueError('Invalid saved method name.')
        row=dict(job=job,name=name,applicability=declaration['applicability'],
                 method=declaration['method'],recheck=declaration['recheck'])
        if job not in handled:promoted.append(row)
        by_job[job]=row
    return by_job


def _save(bench,terminal,base,payload,stage_delivery,*,ready=None):
    root=bench.root.parent
    home=te.root_path()
    if home is None:raise InfrastructureToolError('The installed owner Library is unavailable.')
    payload=bind_commands(root,payload)
    data=prepare(bench,terminal,base,payload,ready=ready)
    origin=data['origin'];task=data['task'];info=origin['confirmed_use']
    # A compact confirmation may contain its method terms under tags, even
    # when the case already provided a separate full set of task tags.
    focus=info.get('method_tags')
    if focus is None:
        focus=[t for t in policy.normalize(info.get('tags')or())
               if t['facet']in ('work-kind','subject','technique','wrist','hand-coordination','failure','grasp','contact')] if payload.get('task_memory') else []
    codes=[];skills=[];entry=None;selected=info.get('job')
    step_list=[info,*info.get('steps',[])]
    private={s['job'] for s in step_list if s.get('scope')=='case'and s.get('job')}
    code_specs={};methods={};attachments=[];named_steps={r['job']:r for r in step_list if r.get('job')}
    delivery=stage_delivery()if stage_delivery else {}
    promoted=[r for r in payload.get('reusable')or() if r.get('job')not in private]
    declared=_kinematic_selections(bench,data['proofs'],private,promoted)
    for job,(q,scripts,jr,result)in data['proofs'].items():
        code=te.publish_task_code(home,source_id=origin['source_id'],job=job,_staging=True,
                    request=q,receipt=jr,scripts=scripts,result=result)
        codes.append(code)
        spec=jobs.load_code(code['id'],home,_staging=True)
        jobs.paths(spec['files'])
        code_specs[job]=spec
        if job==selected:entry=manifest(code['id'],spec)
    if codes:origin['task_code_ids']=[row['id']for row in codes]
    if selected and selected not in private and not any(row.get('job')==selected for row in promoted):
        # The method summary and script are two addresses for one tested owner Job.
        loop=' '.join(str(v)for v in task['fast_path'])
        short=re.sub('[^a-z0-9]+','-',(info.get('title')or task['title']).casefold()).strip('-')[:42].strip('-')
        promoted.append(dict(job=selected,name='tested-'+(short or 'method'),applicability=info.get('when')or task['scenario'],
                       method=info['use']+'\n\n'+info['observed']+ ('\n\n'+loop if loop!=info['use'] else ''),recheck=data['walk']['remaining_limits']))
    if 'verified_tool'in info and info.get('scope')!='case' and not any(r.get('evidence')and _op_key(r['evidence'])==_op_key(info['verified_tool'])for r in promoted):
        proof=info['verified_tool']
        evidence={k:proof[k]for k in ('round_index','tool_index','tool_name')}
        stem=re.sub('[^a-z0-9]+','-',info['tool'].lower())[:44].strip('-')
        promoted.append(dict(name='tested-'+(stem or 'procedure'),evidence=evidence,applicability=info.get('when')or task['scenario'],
                         method=info['use']+'\n\n'+info['observed'],recheck=data['walk']['remaining_limits']))
    for n,step in enumerate(step_list[1:],1):
        if step.get('scope','case')!='general':continue
        key=step.get('job');tool=step.get('verified_tool')
        if key and any(r.get('job')==key for r in promoted):continue
        default=(code_specs[key]['request'].get('reason')if key else step.get('tool'))or''
        text=step.get('title')or default or 'method'
        stem=re.sub('[^a-z0-9]+','-',text.casefold()).strip('-')[:38].strip('-')
        proof=dict(job=key)if key else dict(evidence={k:tool[k]for k in ('round_index','tool_index','tool_name')})
        promoted.append(dict(**proof,name='tested-'+(stem or 'step-'+str(n)),applicability=step.get('when')or default or task['scenario'],
                       method=step.get('use')or default or info['use'],recheck=step.get('limit')or data['walk']['remaining_limits']))
    proc={}
    step_proofs={_op_key(s['verified_tool']):s for s in step_list if s.get('verified_tool')}
    for row in promoted:
        if row.get('evidence') and step_proofs.get(_op_key(row['evidence']),{}).get('scope')=='case':continue
        ref=wl._publish(home.parent/'workbench-skills',bench,row,_staging=True,**delivery)
        if row.get('job'):
            folder=home.parent/'workbench-skills'/ref['name'].split(':')[1]
            spec=jobs.from_skill(ref['name'],(folder,read(folder/'PROVENANCE.json')))
            if not spec:raise ValueError('Tested job could not be reconstructed.')
            _,hashes=jobs.paths(spec['files'])
            ref['code']={k:dict(sha256=h)for k,h in hashes.items()}
            methods.setdefault(row['job'],[]).append(ref['name'])
            if row['job']==selected:entry=manifest(ref['name'],spec)
        elif 'evidence'in row:
            ev=row['evidence']
            proc.setdefault(_op_key(ev),{})[ref['name']]=dict(tool=ev['tool_name'],use=row['method'],when=row['applicability'],limit=row['recheck'])
        elif 'probe'in row:
            attachments.append(ft.describe(ref['name'],None,title=row['name'],use=row['method'],
                       limit=row['recheck'],scope='general',tool='probe_operation_control_window'))
        if ref not in skills:skills.append(ref)
    for job,spec in code_specs.items():
        step=named_steps.get(job,{})
        if job in declared:
            row=declared[job]
            step=dict(title=row['name'],when=row['applicability'],use=row['method'],limit=row['recheck']) | step
        inherited=spec['request'].get('reason')or ''
        labels=focus if job==selected else step.get('tags',[])
        refs=list(dict.fromkeys(methods.get(job,[])))
        # Scope belongs to the occurrence. An unchanged shared program may also be used for a case-only step.
        method=ft.describe(spec['id'],spec,title=step.get('title')or inherited or task['title'],
            use=step.get('use')or step.get('when')or inherited,limit=step.get('limit')or data['walk']['remaining_limits'],
            scope='general'if refs else'case',tags=labels,condition=step.get('when',''))
        inputs_from_jobs(method,spec,code_specs,data['proofs'],methods)
        if step.get('observed'):method['observed']=step['observed'][:320]
        attachments.append(dict(method,skills=refs))
        for ref in refs:attachments.append(dict(method,name=ref,codes=[spec['id']]))
    for identity,step in step_proofs.items():proc.setdefault(identity,{'case-operation:'+sha([origin['owner_session'],identity])[:24]:step})
    for identity,aliases in proc.items():
        described=step_proofs.get(identity,{})
        for ref,src in aliases.items():
            step={**src,**described}
            labels=focus if described is info else step.get('tags',[])
            row=ft.describe(ref,None,title=step.get('title')or step['tool'],tool=step['tool'],
                use=step.get('use',''),limit=step.get('limit')or data['walk']['remaining_limits'],
                scope='case' if ref.startswith('case-operation:') else'general',tags=labels,condition=step.get('when',''))
            attachments.append(dict(row,tool_id=identity))
    if entry is None:
        if 'verified_tool' not in info:raise ValueError('An actual operation is required for a procedural method.')
        entry=dict(tool=info['tool'],kind='procedure',use=info['use'],round_index=info['verified_tool']['round_index'],
                   method=next(iter(proc[_op_key(info['verified_tool'])])))
    for r in attachments:r['owner_confirmed']=True
    origin.update(reuse_entry=entry,method_index=attachments)
    origin['family_tx']=sha(dict(owner=origin,fields=payload))
    detail=root/'CASE_WALKTHROUGH.json'
    record=dict(schema='dex-owner-case-walkthrough-v1',status='recorded_after_owner_signoff',**data['walk'])
    if detail.is_file() and read(detail)!=record:
        # Never rewrite an earlier owner's audit evidence.
        detail=root/('CASE_WALKTHROUGH_'+origin['family_tx']+'.json')
    write(detail,record)
    refs=store_family(home,task,data['walk'],data['summary'],origin,skills,payload.get('family_updates')or[])
    result=dict(status='recorded',summary=data['summary'],protocol=policy.VERSION,skills=skills,
        owner_session=origin['owner_session'],terminal_sha256=origin['terminal_sha256'],
        confirmed_use=info,task_codes=codes,task_experience=refs['case'],task_guides=[refs['guide']],
        walkthrough=dict(path=str(detail),sha256=file_hash(detail)),family_key=origin['family_key'],
        task_memory_verified=True,reuse_entry=entry,method_feedback=payload.get('method_feedback')or[])
    # The compatibility receipt is derived from the same job identities. A final
    # case-only scope overrides a prior request to share this particular Job.
    result['selected_kinematic_skills']=[methods[job][0] for job in declared]
    if not check_record(home,result):raise ValueError('Publication not durable.')
    if (home.parent/'CATALOG.json').is_file():
        from .library_catalog import _entry
        a,b,methods=_entry(home,origin['family_tx'])
        if a['id']!=refs['case']['id'] or b['id']!=refs['guide']['id'] or {s['name']for s in skills} - set(methods):
            raise ValueError('Stage publication is incomplete. Resume this owner without rerunning the signed program.')
    if declared:
        indexed={r['name']:r for r in skills}
        requested=[indexed[name]for name in result['selected_kinematic_skills']]
        selection=root/'KINEMATIC_SKILL_PUBLICATION.json'
        write(selection,requested)
        if read(selection)!=requested:raise InfrastructureToolError('Unreadable selected method receipt.')
    write(root/RECEIPT,result)
    if read(root/RECEIPT)!=result:raise InfrastructureToolError('Unreadable owner receipt.')
    return result

def save(bench,terminal_result,origin,stage_delivery,*,defer_selection=False,**fields):
    root=bench.root.parent;terminal=terminal_result()
    if (defer_selection and not _applying.get() and any(v is not None for v in fields.values())
            and (terminal is None or terminal.get('state')=='ready')):
        return dict(status='bound_to_this_program_only',submitted_sha256=sha({k:v for k,v in fields.items() if v is not None}),
            next='Return the selected stage result in this program. Only its acceptance can publish this entry.')
    if not terminal or terminal.get('state')!='ready':
        raise ToolFeedbackError('Select the stage result in this original role first. The same evidence will be available.')
    check_owner_mode(te.root_path(),origin)
    pending=root/PENDING
    with lock(root/'.retrospective.lock'):
        if check(root,terminal):return read(root/RECEIPT)
        if (root/RECEIPT).exists():
            previous=root/RECEIPT
            if read(previous).get('protocol')==policy.VERSION:
                raise InfrastructureToolError('An existing publication belongs to a different owner or selection.')
            copy=root/('CASE_RETROSPECTIVE_ORIGINAL_'+file_hash(previous)+'.json')
            if not copy.is_file():wl.atomic_text(copy,previous.read_text())
        record=read(pending) if pending.is_file()else {}
        key=sha(dict(root=str(root.resolve()),selection=terminal,stage=origin['stage']))
        if record and record.get('selection')!=key:raise InfrastructureToolError('Pending owner identity changed.')
        state=record.get('payload',{})
        for k,v in fields.items():
            if v is None:continue
            if k in ('task_memory','confirmed_use') and state.get(k):
                if k=='confirmed_use':
                    if 'job' in v:
                        for old in ('tool','round_index','tool_index'):state[k].pop(old,None)
                    if 'tool'in v:state[k].pop('job',None)
                state[k]=dict(state[k],**v)
            else:state[k]=v
        record=dict(selection=key,payload=state)
        write(pending,record)
        for backoff in (0,0.1,0.6,2):
            if backoff:time.sleep(backoff)
            try:
                ready={}
                result=_save(bench,terminal,origin,state,stage_delivery,ready=ready)
                pending.unlink(missing_ok=True)
                return result
            except OSError as error:
                if backoff==2:raise InfrastructureToolError('Original publication retained; retry only the interrupted store operation.')from error
            except (ToolFeedbackError,TypeError,ValueError,KeyError,IndexError)as error:
                if ready:record['ready_use']=ready
                record['missing']=[str(error)[:420]]
                if not state.get('task_memory') and not state.get('confirmed_use',{}).get('title'):
                    if 'title, when, observed, use, limit, tags' not in str(error):
                        record['missing'].append('title, when, use, observed, limit and tags in confirmed_use, or task_memory')
                elif 'confirmed_use' not in state and 'confirmed_use' not in str(error):
                    record['missing'].append('confirmed_use by this stage owner')
                write(pending,record)
                return dict(status='awaiting_original_owner',**details(root))

def begin(root,stage,selection):
    request=dict(protocol=policy.VERSION,stage=stage,owner_session=str(root.resolve()),selection=selection,terminal_sha256=sha(selection))
    p=root/SELECTION
    if p.is_file()and read(p)!=request:raise InfrastructureToolError('Original stage selection identity changed.')
    if not p.is_file():write(p,request)

def restore(root,stage):
    p=root/SELECTION
    if not p.is_file():return None
    r=read(p)
    if (r.get('owner_session')!=str(root.resolve())or r.get('stage')!=stage or r.get('protocol')!=policy.VERSION
            or sha(r['selection'])!=r['terminal_sha256']or r['selection'].get('state')!='ready'):
        raise InfrastructureToolError('Owner selection and closeout do not match.')
    return r['selection']

def jobs_for_owner(bench,history):
    # Select names from already loaded results. No PFS history enumeration.
    result=[];seen=set();named=[];known=set()
    for row in reversed(history):
        for call in reversed((row.get('execution')or{}).get('tool_calls')or()):
            fb=call.get('feedback')or{}
            if not fb.get('ok'):continue
            val=fb.get('value')or{}
            name=call['name']
            if name not in known and len(named)<6 and name.startswith(('measure_','stage_','prepare_','verify_','probe_','select_','record_operation','review_','apply_')):
                named.append(dict(tool=name,round_index=row.get('round')));known.add(name)
            if name not in ('run_case_command','run_case_skill','poll_case_command') or not isinstance(val,dict):continue
            job=val.get('job')
            if not job or job in seen or val.get('status')!='completed':continue
            seen.add(job)
            if len(result)<6:
                result.append(dict(job=job,tool=name,outputs=list((val.get('artifact_sha256')or{}).keys())[:5],
                        purpose=str((call.get('kwargs')or{}).get('reason')or'')[:120]))
        if len(result)>=6 and len(named)>=2:break
    return dict(recent_completed=result,retained_operations=named)


def _saved_publication(root):
    # A legacy error receipt is audit history, not a published case.
    path=root/RECEIPT
    if not path.is_file():return False
    old=read(path)
    return not (old.get('status')=='recorded' and not old.get('protocol')
                and old.get('task_experience_write_error') and not old.get('task_experience'))

def retry_pending(root):
    if not (root/PENDING).is_file() or _saved_publication(root):return False
    item=read(root/PENDING)
    return bool(not item.get('missing') and item.get('payload',{}).get('confirmed_use'))


def apply_same_program(root,selection,history,tools):
    # The normal program receipt already contains the arguments. No side effects
    # until this specific program has passed the unchanged stage acceptor.
    if not history or _saved_publication(root) or retry_pending(root):return
    row=history[-1]
    run=row.get('execution')or{}
    if not row.get('accepted_by_host') or not run.get('ok') or (row.get('host_terminal_result') or run.get('value'))!=selection:return
    for call in reversed(run.get('tool_calls',())):
        if call.get('name')!='record_case_retrospective':continue
        fb=call.get('feedback')or{};reply=fb.get('value')or{}
        if not fb.get('ok') or not isinstance(reply,dict) or reply.get('status')!='bound_to_this_program_only':continue
        if call.get('args'):return
        fields={k:v for k,v in (call.get('kwargs')or{}).items() if v is not None}
        if sha(fields)!=reply.get('submitted_sha256'):return
        token=_applying.set(True)
        try:return next(t for t in tools if t.name=='record_case_retrospective').invoke([],fields)
        finally:_applying.reset(token)


@contextmanager
def owner_claim(root,resuming):
    if not resuming:root.parent.mkdir(parents=True,exist_ok=True)
    file=root.parent/('.'+root.name+'.library-owner.lock')
    fd=os.open(file,os.O_WRONLY|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as err:raise InfrastructureToolError('The original stage owner is still running.')from err
        yield
    finally:os.close(fd)

def owner_turn(root,stage,selection,row):
    # Bound to one original owner and one accepted turn. Stored inside the
    # existing atomic session checkpoint, before the separate method intent.
    tag=sha(dict(protocol=policy.VERSION,stage=stage,owner_session=str(root.resolve()),
                 selection=selection,accepted_turn=row))
    return dict(round=row['round'],sha256=tag)

def interrupted_program(root,stage,status):
    """Only offer an actually finished slot to the original result verifier.
    The session lock, route, saved model request, trace and program still apply.
    A partial result never changes eligibility for dispatch.
    """
    if status.get('status')!='running' or status.get('stage')!=stage:return False
    n=len(status['rounds'])
    slot=root/f'round_{n:03d}'
    if not (slot/'program/RESULT.json').is_file() or (root/f'round_{n+1:03d}').exists():return False
    if slot.resolve()!=slot:return False
    paths=[slot/'model/call.json',slot/'program/RESULT.json',slot/'program/TOOL_TRACE.json']
    if not all(p.is_file() and p.resolve()==p for p in paths):return False
    ledger=read(paths[0])
    return (ledger.get('status')=='complete' and ledger.get('stage')==stage and ledger.get('round')==n
            and bool(ledger.get('request_uid')) and ledger.get('provider_invocation_committed') is True)

def restore_pending(root,stage,status):
    current=restore(root,stage)
    if current is not None:
        if current!=status.get('value') or status.get('library_pending') is not True:
            raise InfrastructureToolError('Original stage result and Library selection differ.')
        return current
    if status.get('library_pending') is not True:return None
    # The owner lock, tool table, original inputs and route have been checked
    # by session.run. Never manufacture a missing marker from a bare decision.
    if not interrupted_owner(root,stage,status):
        raise InfrastructureToolError('Missing committed owner turn for Library publication.')
    current=status['value']
    begin(root,stage,current)
    return current

def interrupted_owner(root,stage,status):
    """Only an accepted, committed turn can resume a publication. Existing request proofs still apply."""
    if (status.get('status')!='running' or status.get('stage')!=stage or status.get('library_pending') is not True
            or not status.get('rounds')):return False
    current=restore(root,stage)
    history=status['rounds']
    turn=status.get('library_owner_turn')
    if turn is not None:
        index=turn.get('round') if isinstance(turn,dict)else None
        if type(index)is not int or not 0<=index<len(history):return False
        if turn!=owner_turn(root,stage,status.get('value'),history[index]):return False
        if current is None and index!=len(history)-1:return False
    if current is None:
        if (root/SELECTION).is_symlink()or (root/PENDING).exists()or (root/RECEIPT).exists():return False
        current=status.get('value')
        if not isinstance(current,dict)or current.get('state')!='ready':return False
        if turn is None:return False
    elif current!=status.get('value'):return False
    n=len(history)
    if (root/f'round_{n:03d}').exists():return False
    for i in reversed(range(n)):
        row=history[i]
        if row.get('round')!=i or row.get('accepted_by_host') is not True:return False
        execution=row.get('execution')or{}
        result=root/f'round_{i:03d}'/'program'/'RESULT.json'
        if not result.is_file() or result.resolve()!=result or read(result)!=execution:return False
        if (row.get('host_terminal_result') or execution.get('value'))!=current:return False
        if turn is None or i==index:return True
    return False

def finish_pending(root,stage,selection):
    path=root/PENDING
    if not path.exists():return
    # A crash immediately after fsync of the receipt can leave only the intent.
    if read(path).get('selection')!=sha(dict(root=str(root.resolve()),selection=selection,stage=stage)):
        raise InfrastructureToolError('Pending publication belongs to another owner.')
    path.unlink(missing_ok=True)
    sync_directory(root)
