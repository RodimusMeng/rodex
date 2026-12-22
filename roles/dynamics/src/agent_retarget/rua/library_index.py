"""Stage-local, read-only search projection. The immutable record remains the execution authority."""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import re
from . import library_facets as ft,library_policy as pol,library_language as lang,library_terms as lex
from . import library_jobs as jobs,task_experience as te
from .library_vocabulary import TASK_NAMES
from .library_catalog import checked
ROLE='reference.native_operation'
KIN=ROLE=='reference.kinematics'
def check_home(home):
    if home is None:return
    home=Path(home); p=home.parent/'LIBRARY_STAGE.json'
    try:stat=p.stat()
    except FileNotFoundError:return checked(home,'LIBRARY_STAGE.json',absent=True)
    _check(p,stat.st_ino,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_size,os.getenv('DEX_RUA_KINEMATIC_LIBRARY'))
@lru_cache(maxsize=8)
def _check(path,ino,mtime,ctime,size,mode):
    info=json.loads(checked(path.parent/'task-experiences','LIBRARY_STAGE.json'))
    if info.get('stage')!=ROLE or (KIN and info.get('input_mode')!=mode):
        raise ValueError('Stage Library or input authority mismatch.')
def stamp(home):
    check_home(home)
    f=home/'method-index'/'current.json'
    try:st=f.stat()
    except FileNotFoundError:return (home,checked(home,'task-experiences/method-index/current.json',absent=True))
    return (home,(st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_size))
@lru_cache(maxsize=2)
def _bundle(home,state):
    if not state:return {}
    p=home/'method-index';head=json.loads(checked(home,'task-experiences/method-index/current.json'))
    if head.get('stage')!=ROLE or not re.fullmatch('[a-f0-9]{64}',head.get('sha256','')):raise ValueError('Invalid method index pointer')
    block=(p/(head['sha256']+'.json.gz')).read_bytes()
    if te.digest(block)!=head['sha256']:raise ValueError('Changed Library method index')
    raw=gzip.decompress(block)
    if te.digest(raw)!=head['source_sha256']:raise ValueError('Invalid Library content')
    value=json.loads(raw)
    if (value['role']!=json.loads(checked(home,'LIBRARY_STAGE.json'))
        or value['version']!=ft.FORMAT or value['dictionary']!=ft.VOCAB or len(value['records'])!=head['count']):
        raise ValueError('Refresh the matching stage method index for this release')
    return value

def frozen(home,state):
    return _bundle(home,state).get('records',{})

def builtins():
    if ROLE=='reference.native_operation'and hasattr(te,'workbench_python_catalog'):
        for module in te.workbench_python_catalog():
            for field in module['functions'].split(','):
                name=field.strip()
                if not name or name not in ft.FUNCTIONS:continue
                symbol=module['module']+'.'+name
                yield dict(name=symbol,title=name,kind='python',scope='general',
                    tags=ft.canonical(ft.unpack(ft.FUNCTIONS[name])),key=symbol,cases=[],
                    when=module['when'][:190],python='from '+module['module']+' import '+name)
    if ROLE=='reference.native_operation':
        for name,subject,applicability in [('directed_station', 'axis-error', 'Compare a directed body axis and a tool station against GT at saved samples. Keep full orientation error for roll-sensitive tasks.'), ('signed_pair_yaw', 'signed-yaw', 'Project the moving body +X onto the moving receiver XY. Signed angle about receiver +Z. Keep valid samples only. Wrapped residual cannot count turns.'), ('shared_lead', 'shared-lag', 'Both bodies lag their GT motion. Estimate a local monotone lead from uniform GT samples. Choose channels explicitly and check against the unmodified control parent.'), ('replay_load_intervals', 'load-interval', 'Reconstruct normal loads and object poses on the same independent replay samples. For measured loads use draft body_load.')]:
            symbol='agent_retarget.rua.library_physics.'+name
            yield dict(name=symbol,title=name,kind='python',scope='general',key=symbol,cases=[],
                       tags=ft.canonical(ft.unpack(ft.FUNCTIONS[name])),
                       specific_subject=subject,when=applicability,python='from agent_retarget.rua.library_physics import '+name)
    if ROLE=='reference.native_operation' and (Path(__file__).resolve().parents[3]/'library/skills/review-native-transition/scripts/transition_audit.py').is_file():
        name='installed:review-native-transition'
        for op,traits in (('draft_windows',('read measure analyze','draft contact-load object-gt support','hold')),
                          ('grip_path_draft',('measure analyze','draft slip palm relative-pose','grip hold'))):
            base=dict(object_id='<object ID>',window_s=['<start_s>','<end_s>'])
            yield dict(name=name,kind='installed',scope='general',key=name+'#'+op,cases=[],tags=ft.canonical(ft.unpack(traits)),
                select=['request'],title=op.replace('_',' '),outputs=['report.json'],
                when='Recorded whole-action draft. Choose current or retained. A probe is a different input.',
                request=dict(operation=op,scope='<current|retained>',**(
                    dict(queries=[dict(phase_id='<source phase>',**base)]) if op=='draft_windows' else base)))
    if KIN and os.getenv('DEX_RUA_KINEMATIC_LIBRARY')in ('strong','weak'):
        for op,traits in (('clearance',('inspect measure compute','clearance collision geometry hand','')),
                          ('construct',('fit build','reference wrist finger ik','grip'))):
            name='installed:kinematic-workbench'
            yield dict(name=name,kind='installed',scope='general',key=name+'#'+op,cases=[],tags=ft.canonical(ft.unpack(traits)),
                select=['request'],title='kinematic '+op,
                when='Selected kinematic reference with its own model and bindings.',request=dict(candidate_id='<chosen ID or parent>',operation=op,**(
                dict(stages='<chosen intervals>',recipe='<object-local adjustments>')if op=='construct'else dict(window_s=['<start>','<end>']))))
def mapping(t):
    k,v=pol.facet(t[0]),pol.slug(t[1])
    k,v=lang.typed(k,v)
    return k,pol.term(k,v)
def keys(tags):
    result=set()
    for k,v in tags:
        result.add(mapping((k,v)))
    if ('failure','clearance')in result:result.add(('subject','clearance'))
    if ('failure','slip')in result:result.add(('subject','slip'))
    for parent,children in lex.PARENTS.items():
        if any(('operation-element',v)in result for v in children):result.add(('operation-element',parent))
    return result
def where(name,route):
    if route=='prelude':return dict(tool='read_prelude_skill',arguments=dict(path=name.replace(':','/',1)if name.startswith('task-')else name))
    return dict(tool='read_operation_method',arguments=dict(name=name))
def _guide_kind(row):
    """Identify the backing text without inventing a step or an owner sign-off."""
    task=row['task']
    steps=task.get('fast_path') or []
    if any(isinstance(v,str) and v.strip() for v in steps):return 'from_original_fast_path'
    notes=[v.strip() for v in task.get('breakthroughs') or [] if isinstance(v,str) and v.strip()]
    summary=(row.get('summary') or '').strip()
    if any(v!=summary for v in notes):return 'from_original_breakthroughs'
    # A legacy summary can be a copy of the task title with no retrospective.
    if summary and (notes or row['origin'].get('retained_note')):return 'from_original_summary'

def record_allowed(o):
    return not (o.get('evidence_grade')in (*pol.BAD,'historical_source_only') or o.get('stage')not in (None,ROLE))
def which(o):
    return pol.uid_of(o)if o.get('input_mode')!='weak'else None
def owner_tags(row):
    info=row['origin']
    taglist=ft.pairs(pol.evidence(row))
    if (uid:=which(info)):taglist.append(('task-class',TASK_NAMES[uid]))
    return keys(taglist)
def compiled_python(heads):
    for home,state in reversed(heads):
        signatures=_bundle(home,state).get('python_entries',{})
        if signatures:return signatures
    return {}

def _known_groups(rows):
    """A new owner address may use an already grouped program. Preserve scope."""
    groups={}
    for r in rows:
        family=r.get('method_family')
        if not family or r.get('kind')!='script' or not eligible(r):continue
        key=(r['scope'],r['key'])
        if groups.setdefault(key,family)!=family:groups[key]=None
    return groups

def _display_step(r,groups):
    if r.get('kind')=='script' and not r.get('method_family'):
        family=groups.get((r.get('scope'),r.get('key')))
        if family:return dict(r,method_family=family)
    return r


def _confirmed_aliases(method,origin,labels):
    # Method terms belong to the actual confirmed job/tool, not to its entire task.
    if not method.get('owner_confirmed') or not origin.get('family_tx') or not record_allowed(origin):return
    selected=origin.get('confirmed_use') or {}
    for step in (selected,*(selected.get('steps') or ())):
        if method.get('job'):
            if step.get('job')!=method['job']:continue
        else:
            evidence=step.get('verified_tool')
            if not evidence or not method.get('tool_id'):continue
            from .library_closeout import _op_key
            if _op_key(evidence)!=method['tool_id']:continue
        if step.get('scope')=='case' and method.get('scope')!='case':continue
        for row in (step.get('method_tags',step.get('tags')) or ()):
            if (not isinstance(row,dict) or not isinstance(row.get('aliases'),(list,tuple)) or
                    not isinstance(row.get('facet'),str) or not isinstance(row.get('value'),str)):continue
            pair=mapping((row['facet'],row['value']))
            k,v=pair
            if pair not in labels or k not in ('technique','hand-coordination','subject','work-kind',
                'wrist','grasp','failure','contact','operation-element','operation-direction','object-type','object-name'):continue
            for name in row['aliases']:
                if (not isinstance(name,str) or not name.strip() or len(name)>160 or
                        any(z in name for z in '|:\n\r')):continue
                other=mapping((k,name))
                if (other[0]!=k or other in labels or other[1] in pol.INVALID or not other[1]
                    or lang.OPPOSITE.get(pair)==other or lang.OPPOSITE.get(other)==pair):continue
                # A local nickname cannot repurpose an established type, action or side.
                if other[1] in pol.SPELLING.get(k,{}) or other[1] in pol.SPELLING.get(k,{}).values():continue
                if k in ('operation-element','operation-direction') and other[1] in pol.DIRECTIONS:continue
                if k=='object-name' and (other[1] in pol.TYPES or other[1] in pol.ASSET_NAMES.values()):continue
                yield other,pair

def _owner_method(item,groups,origin):
    """Read the tested step, never labels or limitations from another Job.
    This view is built at index load. The signed method, aliases and old
    publication hashes are unchanged, including pre-update records.
    """
    row=_display_step(item,groups)
    if not (row.get('owner_confirmed') and row.get('job') and origin.get('family_tx')):return row
    selected=origin.get('confirmed_use') or {}
    for step in (selected,*(selected.get('steps') or ())):
        if step.get('job')!=row['job']:continue
        result=dict(row)
        # A change of scope can retract this exact Job from this task, never
        # another task which independently uses the same implementation.
        codes=[x for x in (row['name'],*row.get('codes',())) if x.startswith('task-code:')]
        if (len(codes)==1 and origin.get('family_key') and record_allowed(origin) and
                all(step.get(k) for k in ('request_sha256','result_sha256'))):
            result['_owner_job']=(origin['family_key'],origin.get('source_id'),codes[0],row['key'],
                                  row['job'],step['request_sha256'],step['result_sha256'])
        # Some compact publications reused the primary case limit as the
        # default for every secondary Job. It is not a step-specific statement.
        if (step is not selected and not step.get('limit') and selected.get('limit')
                and row.get('limit')==selected['limit'][:240]):
            result['limit']='No separate limit recorded for this step. Check the case limits and current inputs.'
        for key in ('when','limit'):
            full=step.get(key)
            if not isinstance(full,str) or not full.strip():continue
            # Small, complete statements. Longer owner descriptions keep
            # their own page, with an explicit indication that more follows.
            full=full.strip()
            if len(full)>560:
                lines=list(re.finditer(r'(?<=[。！？])|(?<=[.!?])(?=\s)',full[:536]))
                n=lines[-1].start() if lines else full.rfind(' ',0,536)
                full=full[:n if n>96 else 536].rstrip()+'… [see full method]'
            result[key]=full
        return result
    return row

def _superseded_jobs(data,hidden,rows):
    """Last explicit scope per exact tested Job, including intervening other solutions."""
    jobs=defaultdict(set)
    for cid,step in rows:
        if token:=step.get('_owner_job'):jobs[cid].add(token)
    retired=set()
    if not jobs:return retired
    for cid,record in data.items():
        owner=record.get('origin',{})
        if (cid in hidden or record['kind']!='case' or not owner.get('family_tx')
                or not owner.get('confirmed_use') or not owner.get('family_key')):continue
        seen=set();path=set()
        while cid in data and cid not in path:
            row=data[cid];origin=row.get('origin',{})
            if row['kind']!='case' or not _same_task(owner,origin):break
            path.add(cid)
            # _owner_job includes source, Code, signature, Job and both receipts.
            # A row can expose both Skill and Code. Resolve them as one decision.
            tested=jobs.get(cid,())
            retired.update((cid,job)for job in tested if job in seen)
            seen.update(tested)
            cid=origin.get('supersedes_case')
    return retired

def _shared_alias(row,prior):
    # A separate family can still offer this exact Job as a shared Skill.
    # Family may differ. Source, Code, signature, Job and both receipts may not.
    a=row.get('_owner_job')
    b=prior.get('_owner_job')
    return bool(a and a[1] and b and a[1:]==b[1:] and row['scope']=='general' and prior['scope']=='case')

def methods_for_rows(data,heads):
    for home,state in heads:
        for v in frozen(home,state).values():
            yield v
    # New publications already carry the same small per-step projection. Failed
    # partial writes cannot be visible until the paired owner commit exists.
    known=None
    for cid,r in data.items():
        if r['kind']!='case':continue
        for item in r['origin'].get('method_index',[]):
            if known is None:known=_known_groups(v for home,state in heads for v in frozen(home,state).values())
            yield dict(_owner_method(item,known,r['origin']),cases=[cid])
    examples=compiled_python(heads)
    for row in builtins():
        if row['kind']=='python':row.update(examples.get(row['name'],{}))
        yield row

def _same_task(origin,other,scoped=False):
    """An exact task is narrower than a display group. In particular, a
    similar title or a guessed UID must not grant replacement authority.
    """
    if not record_allowed(other) or other.get('stage')!=ROLE or origin.get('stage')!=ROLE:return False
    if other.get('archive_only') or not other.get('terminal_sha256'):return False
    key=origin.get('family_key')
    if other.get('family_key'):
        return bool(key and other.get('confirmed_use') and other.get('family_tx') and
                    other['family_key']==key and other.get('scope')==origin.get('scope'))
    uid=origin.get('source_id');src=other.get('source_id')
    if uid not in pol.SOURCE or src not in pol.SOURCE or origin.get('input_mode')=='weak':return False
    def mode(o):
        value=o.get('input_mode')
        return 'strong' if value is None and scoped else value
    if mode(origin)!=mode(other) or origin.get('embodiment')!=other.get('embodiment'):return False
    return (origin.get('scope',{}).get('source_task')==pol.SOURCE[uid][3]==pol.SOURCE[src][3]
            and other.get('author')=='original_stage_owner')

def _same_method(r):
    """Compare execution contracts. A reused implementation never replaces
    a case's parameters, archived evidence, input bindings or parent choice.
    """
    if r.get('kind')=='script' and r.get('key'):
        return (r['scope'],'script',r['key'])
    if r.get('kind')=='procedure' and r.get('tool') and r.get('when'):
        # Keep distinct uses of a tool. An identical recipe may have different evidence.
        return (r['scope'],'procedure',ft.digest([r['tool'],r['when'],r.get('limit'),r.get('tags'),r.get('use'),r.get('title')]))
    return None

def _input_contract(r):
    return ft.digest([r.get('external_slots') or 0,r.get('requires_draft')or 0,r.get('requires_probe')or 0,
        bool(r.get('guide_from_candidate')),bool(r.get('control_constructor')),
        [(x.get('slot'),x.get('artifact'),x.get('via')) for x in r.get('feeds') or ()],r.get('outputs')or[]])

def compare_submission(home,origin,old):
    """Compare a proposed owner publication against its own mounted Library.
    Reuse the stage catalog. No new model calls, job runs or mutable index.
    """
    from .library_catalog import bulk
    data=bulk(home,0)
    if data is None:
        # Private development stores predate compiled manifests.
        data=te.catalog(home)
    own=origin.get('source_id')
    same=[];nearby=False
    snapshot=view(data,home) if data else None
    scoped=bool(snapshot and snapshot.implicit_strong)
    published=dict(origin,input_mode='strong') if scoped and origin.get('input_mode') is None else origin
    group=ft.display_key({'origin':published,'id':'task-case:'+origin['family_key']})
    if snapshot:
        for cid in snapshot.group.get(group,()):
            row=data[cid];prior=row['origin']
            if _same_task(origin,prior,scoped):
                if not prior.get('family_tx') and cid not in snapshot.gone:same.append(cid)
            elif cid not in snapshot.gone and record_allowed(prior):nearby=True
    result=dict(group=group,action=('replace' if old else 'attach_history' if same else 'add_variant' if nearby else 'add'),
                prior_case_count=len(same),prior_case_digest=ft.digest(sorted(same)))
    if old:
        result.update(previous_guide=old['guide']['id'])
    # Use the existing implementation fingerprint. A script and its Skill
    # address share one execution; separate operations keep their own evidence.
    joined=[];seen=set()
    for item in origin.get('method_index',()):
        key=_same_method(item)
        if not key or key in seen:continue
        seen.add(key)
        if not snapshot:continue
        scope=key[0]
        if scope=='case':
            refs=[n for cid in snapshot.group.get(group,()) if _same_task(origin,data[cid]['origin'],scoped)
                  and data[cid]['origin'].get('source_id')==own for n in snapshot.by_case[cid]]
        else:
            refs=snapshot.by_tag.get(('scope',scope),())
        # One association per implementation, with no copied parameter or code defaults.
        matches=(n for n in refs if n not in snapshot.previous and
                 not snapshot.items[n].get('original_job_only') and eligible(snapshot.items[n]) and _same_method(snapshot.items[n])==key)
        shape=_input_contract(item)
        best=min(matches,key=lambda n:(_input_contract(snapshot.items[n])!=shape,snapshot.rank(n)),default=None)
        if best is None:continue
        prior=snapshot.items[best]
        joined.append([item['name'],prior['name'],
             'same_entry' if shape==_input_contract(prior) else 'different_inputs'])
    if joined:result['shared_implementations']=joined
    return result


def related_implementations(index,ident,steps):
    """Keep distinct, still usable recipes accessible on the paired entry.
    Historical addresses remain with the original signer, never in the new
    Guide's measured steps. Only active shared methods are suggested here.
    """
    record=index.data[ident]
    origin=record['origin']
    links=[ident] if record['kind']=='guide' else index.by_guide.get(ident,())
    report=next((index.data[g]['library_update']for g in links if g in index.data and
             index.data[g].get('origin',{}).get('family_tx')==origin.get('family_tx')and
             index.data[g].get('library_update')),None) or origin.get('library_update')or{}
    if not (report.get('prior_case_count') or report.get('prior_cases') or origin.get('supersedes_case')):return []
    if (ident in index.gone or not origin.get('confirmed_use') or not origin.get('family_tx')
            or ident not in index.by_group or report.get('group',index.by_group[ident])!=index.by_group[ident]):return []
    # Only the Guide paired to each owner transaction can change this
    # task's choice. Traverse newest first. An omitted preference is not a
    # decision. Code/Skill aliases share the exact execution signature.
    choices={}
    def remember(owner,links):
        for gid in links:
            row=index.data.get(gid,{})
            if row.get('kind')!='guide' or row.get('origin',{}).get('family_tx')!=owner.get('family_tx'):continue
            guide=row['guide']
            for stop,names in ((True,(x['method']for x in guide.get('retired_for_this_family',()))),
                               (False,guide.get('preferred_methods',()))):
                for name in names:
                    n=index.by_name.get(name)
                    item=index.items[n]if n is not None else {}
                    token=('script',item['key'])if item.get('kind')=='script' else ('name',name)
                    choices.setdefault(token,stop)
    remember(origin,links)
    active={(_same_method(index.items[i]),_input_contract(index.items[i]))for i in steps}
    past=origin.get('supersedes_case')
    visited=set()
    prior=set()
    allowed=index.by_group[ident]
    while past and past not in visited and index.by_group.get(past)==allowed:
        visited.add(past)
        other=index.data[past]
        if other['kind']!='case' or not _same_task(origin,other['origin'],index.implicit_strong):break
        remember(other['origin'],index.by_guide.get(past,()))
        prior.update(index.by_case.get(past,()))
        past=other['origin'].get('supersedes_case')
    # The immutable Guide stores a count and hash, not a growing copy of its group.
    for case in index.group.get(allowed,()):
        if case in index.gone or index.by_group.get(case)!=allowed:continue
        source=index.data[case]
        if (source['kind']=='case' and not source['origin'].get('family_tx')
                and _same_task(origin,source['origin'],index.implicit_strong)):
            prior.update(index.by_case.get(case,()))
    options=[]
    for i in sorted(prior,key=index.rank):
        r=index.items[i]
        if (i in index.previous or r['scope']!='general' or not eligible(r) or r.get('original_job_only')
                or r['kind']!='script' or choices.get(('script',r['key'])) or
                any(choices.get(('name',n)) for n in (r['name'],*r.get('skills',()),*r.get('codes',())))):continue
        key=(_same_method(r),_input_contract(r))
        if key in active or not key[0]:continue
        active.add(key);options.append(i)
    return options


class Index:
    def __init__(self,data,heads):
        self.data=data
        self.group=defaultdict(list);self.by_group={}
        self.by_case=defaultdict(list);self.by_name={};self.by_tag=defaultdict(set)
        self.by_guide=defaultdict(list);self.derived=defaultdict(set)
        self.by_source_task=defaultdict(list)
        self.method_tags=[];self.items=[];self.variants=defaultdict(list)
        self.step_aliases=defaultdict(dict)

        self.gone=pol.retired(data)
        self.previous=set()
        self.scopes={g:r for home,state in heads for g,r in _bundle(home,state).get('guide_scopes',{}).items()}
        self.guide_cases={}
        # Display only. A legacy record with no mode may share a display group
        # inside a physically verified strong partition. Never promote weak data
        # or rewrite scientific authority, publication keys or old receipts.
        scoped=KIN and heads and os.getenv('DEX_RUA_KINEMATIC_LIBRARY')=='strong' and all(
            (p.parent/'LIBRARY_STAGE.json').is_file() and state is not None for p,state in heads)
        self.implicit_strong=bool(scoped)
        def display(row):
            o=row.get('origin',{})
            if scoped and not o.get('input_mode') and o.get('stage')==ROLE:
                return ft.display_key(dict(row,origin=dict(o,input_mode='strong')))
            return ft.display_key(row)
        for cid,row in data.items():
            if row['kind']!='case':continue
            uid=display(row);self.group[uid].append(cid);self.by_group[cid]=uid
            if (source:=which(row['origin'])):self.by_source_task[pol.SOURCE[source][3]].append(cid)
            if cid in self.gone:continue
            for k in keys(ft.pairs(ft.guide_tags(row['task'],row['origin']))) | pol.owner_contact_keys(row) | pol.source_search_keys(row):self.derived[k].add(cid)
        # A Guide still cites the original experience. Its shortcuts may follow only
        # one confirmed, same-source, same-task successor. Never infer from a title.
        next_cases=defaultdict(list)
        for cid,row in data.items():
            prior=row.get('origin',{}).get('supersedes_case')
            if row['kind']=='case' and prior in self.by_group:next_cases[prior].append(cid)
        def latest(cid):
            origin=data.get(cid,{}).get('origin',{})
            uid=pol.uid_of(origin)
            seen=set()
            while uid and cid in next_cases and len(next_cases[cid])==1 and cid not in seen:
                seen.add(cid);new=next_cases[cid][0];owner=data[new]['origin']
                if (self.by_group.get(new)!=self.by_group.get(cid) or not record_allowed(owner)
                        or pol.uid_of(owner)!=uid):break
                cid=new
            return cid
        for gid,row in data.items():
            if row['kind']!='guide':continue
            verified=self.scopes.get(gid)
            cited=row['guide']['case_ids']
            if verified:
                direct=verified['confirmed_cases']
            elif row.get('origin',{}).get('family_tx'):
                # A new Guide belongs to its actual selected task. Preserve differently
                # directed examples as analogies even if cited by the same author.
                current=next((cid for cid in cited if cid in data and data[cid].get('origin',{}).get('family_tx')==row['origin']['family_tx']),None)
                if current is None:continue
                direct=[current]+[cid for cid in cited if cid in data and cid!=current and self.by_group.get(cid)==self.by_group[current] and record_allowed(data[cid]['origin'])]
                analogies=[cid for cid in cited if cid not in direct]
                self.scopes[gid]=dict(confirmed_cases=direct,analogies=analogies,preferred_methods=row['guide'].get('preferred_methods',[]))
            else:direct=cited
            if gid in self.scopes and gid not in self.gone:
                direct=list(dict.fromkeys(latest(cid)for cid in direct))
            self.guide_cases[gid]=direct
            for code in direct:
                if code in self.by_group:
                    self.by_group.setdefault(gid,self.by_group[code])
                    self.by_guide[code].append(gid)
            self.by_group.setdefault(gid,display(row))
        for row in methods_for_rows(data,heads):
            # Explicitly distinguish source-only evidence and old counterexamples.
            if row.get('cases')and not any(c in data and record_allowed(data[c]['origin'])for c in row['cases']):
                # A signed history with a failed note write is never a current guide.
                # A separately sealed script can still be found under its own case.
                # A pre-existing shared Skill can acquire a historical task-code alias
                # in the same import. The importer verifies equal source Job and exact
                # method signature before making that link. Do not hide the Skill.
                bound={row['name'],*row.get('codes',())}
                if not (row.get('kind')=='script' and any(
                            o.get('archive_only') and o.get('stage')==ROLE and o.get('retained_delivery')
                            and o.get('evidence_grade')=='historical_source_only' and bound.intersection(o.get('task_code_ids',()))
                            for o in (data[c]['origin']for c in row['cases']if c in data))):continue
                row=dict(row,original_job_only=True)
            i=len(self.items);self.items.append(row)
            if row.get('cases') and all(c in self.gone for c in row['cases']):
                self.previous.add(i)
            tagset=keys(ft.split(row['tags']))
            if row.get('method_family'):
                code=ft.digest([ROLE,row['method_family']])[:24]
                tagset.add(('method-group',code));self.variants[code].append(i)
            if row['kind']=='python':tagset.add(('format','python'))
            if row['name'].startswith('task-code:')or row['kind']in ('script','python','installed','template'):tagset.add(('format','code'))
            if row['name'].startswith('workbench:')or row['kind']in ('procedure','installed','template'):tagset.add(('format','skill'))
            tagset.add(('scope',row.get('scope','case')))
            # Content addresses may occur in both the replaced and current
            # family. Never let catalog order point a live code name back at
            # the older occurrence. Exact case reads still use by_case.
            prior=self.by_name.get(row['name'])
            if (prior is None or prior in self.previous or i not in self.previous and not
                    (row.get('_owner_job') and row['scope']=='case' and
                     self.items[prior].get('_owner_job') and self.items[prior]['scope']=='general')):
                self.by_name[row['name']]=i
            if row.get('_owner_job') and i not in self.previous:
                # A legacy projection may store only the Code or only the
                # Skill. A retired direct row must not eclipse its live alias.
                for alias in (*row.get('codes',()),*row.get('skills',())):
                    other=self.by_name.get(alias)
                    if other is None or _shared_alias(row,self.items[other]) or (other in self.previous and
                            row['_owner_job']==self.items[other].get('_owner_job')):
                        self.by_name[alias]=i
            for c in row.get('cases',[]):
                if c not in data:continue
                self.by_case[c].append(i)
                tagset.add(('case',c));tagset.add(('case',c.partition(':')[-1]))
                tagset.add(('group',self.by_group[c]))
                uid=which(data[c]['origin'])
                if uid:tagset.add(('task-class',pol.slug(TASK_NAMES[uid])))
            if row.get('owner_confirmed') and len(row.get('cases',()))==1 and i not in self.previous:
                source=row['cases'][0]
                for alias,pair in _confirmed_aliases(row,data.get(source,{}).get('origin',{}),tagset):
                    self.step_aliases[alias][i]=pair
            self.method_tags.append(frozenset(tagset))
            for t in tagset:self.by_tag[t].add(i)
        # Do not retire a genuinely different tested solution merely because its
        # owner published a newer experience. Hide only superseded equivalents.
        active={(m['scope'],m['key'])for n,m in enumerate(self.items)
                if n not in self.previous and eligible(m)}
        current_jobs={m['_owner_job'] for n,m in enumerate(self.items)
                      if n not in self.previous and m.get('_owner_job') and eligible(m)}
        old_rows=self.previous
        replaced=_superseded_jobs(data,self.gone,((cid,row) for row in self.items
                                  if row.get('_owner_job') for cid in row.get('cases',())))
        self.previous={n for n in self.previous if self.items[n].get('superseded_only')
                       or any((cid,self.items[n].get('_owner_job'))in replaced for cid in self.items[n].get('cases',()))
                       or self.items[n].get('_owner_job') in current_jobs}
        withdrawn=self.previous
        self.previous=withdrawn.union(n for n in old_rows if
                       (self.items[n]['scope'],self.items[n]['key'])in active)

        # Restore aliases for surviving historical solutions after recomputing
        # eligibility. Explicit case reads use by_case and keep the old scope.
        for i in sorted(old_rows-withdrawn):
            row=self.items[i]
            if not row.get('_owner_job') or not eligible(row):continue
            for name in (row['name'],*row.get('codes',()),*row.get('skills',())):
                other=self.by_name.get(name)
                if other is None or other in old_rows and (
                        _shared_alias(row,self.items[other]) or other in withdrawn and
                        row['_owner_job']==self.items[other].get('_owner_job')):
                    self.by_name[name]=i
        # Index only the current Guide's confirmed cases and explicit choices.
        # A reusable recommendation is not evidence that this case ran its code.
        self.guide_methods={}
        for gid,cited in self.guide_cases.items():
            if gid not in self.scopes or gid in self.gone:continue
            scope=self.scopes[gid]
            indices={n for c in cited if c in data and c not in self.gone and record_allowed(data[c]['origin'])
                     for n in self.by_case[c]}
            indices.update(self.by_name[name]for name in scope['preferred_methods']if name in self.by_name)
            omit=set(scope.get('method_analogies',()))|set(scope.get('method_references',()))
            omit.update(e['method']for e in data[gid]['guide'].get('retired_for_this_family',()))
            excluded={self.items[self.by_name[name]]['key']for name in omit if name in self.by_name}
            indices={i for i in indices if eligible(self.items[i])and self.items[i]['key']not in excluded}
            self.guide_methods[gid]=indices
    def method_source(self,ident):
        if ident in self.guide_methods:return ident
        if (self.data[ident]['kind']=='case' and ident not in self.gone
                and not self.by_case[ident] and record_allowed(self.data[ident]['origin'])):
            active=[g for g in self.by_guide[ident] if g in self.guide_methods]
            if len(active)==1:return active[0]
        return ident
    def selected_steps(self,id0):
        source=self.method_source(id0)
        if source in self.guide_methods:return sorted(self.guide_methods[source])
        row=self.data[id0]
        case_ids=[id0]if row['kind']=='case' else self.guide_cases.get(id0,[])
        return sorted({n for c in case_ids for n in self.by_case[c]})
    def rank(self,i):
        item=self.items[i]
        # Prefer an actual runnable or importable entry over a prose-only hit.
        # Exact address and procedure-specific queries remain available.
        return (1 if i in self.previous else 0,0 if item['kind']!='procedure'else 1,0 if item.get('owner_confirmed')else 1,
                quality_rank(item),slot_rank(item),
                0 if item.get('scope')=='general'else 1,
                0 if item['kind']in('installed','python')else 1 if item['kind']=='script'else 2,
                0 if item['name'].startswith('workbench:')else 1,
                0 if item.get('outputs')else 1,len(item['tags']),item['name'])
    def group_card(self,ident,hit,route,*,level=''):
        row=self.data[ident];group=self.by_group[ident]
        cases=self.group[group]
        siblings=self.by_guide
        if row['kind']=='case':case=ident
        else:case=next((c for c in self.guide_cases.get(ident,[]) if c in self.data),None)
        if not case:return hit
        raw=self.data[case];gids=[g for g in siblings[case]if g not in self.gone]
        if row['kind']=='guide':gids=[ident]
        fused=dict(group=group,experience=case,variants=len(cases))
        if ident in self.scopes:
            scope=self.scopes[ident]
            hit=dict(hit,preferred_methods=scope['preferred_methods'],case_count=len(scope['confirmed_cases']))
            n=len(scope.get('analogies',()))+len(scope.get('method_analogies',()))
            if n:fused['analogies_on_read']=n
        if gids:
            fused['guide']=gids[0]
        elif record_allowed(raw['origin']):
            kind=_guide_kind(raw)
            if kind:
                fused['guide']=dict(source=case,kind=kind)
                if level=='guide':
                    hit=dict(hit,kind='guide',projection=kind,tags=ft.guide_tags(raw['task'],raw['origin']))
            else:fused['guide_status']='no_retained_guidance'
        source=self.method_source(ident)
        if source in self.guide_methods:
            fused['steps']=sum(1 for _ in self.distinct(self.guide_methods[source]))
            if source!=ident:fused['methods_from_guide']=source
        else:fused['steps']=sum(1 for _ in self.distinct(self.by_case[case],variants=True))
        if len(cases)>1:fused['expand']='task-tag:group:'+group+'|view:history'
        return dict(hit,task_group=fused)
    def enrich(self,result,ident,route):
        r=self.data[ident]
        stub=self.group_card(ident,{'id':ident},route)
        result['task_group']=stub.get('task_group')
        if r['kind']=='case' and ident in self.gone:
            result['status']='historical_exact_case'
        if r['kind']=='case' and result.get('task_group')and isinstance(result['task_group'].get('guide'),dict):
            task=r['task']
            result['guide']=dict(origin='original case excerpts, not a separate owner sign-off',
                tags=ft.guide_tags(task,r['origin']),title=task['title'],scenario=task.get('scenario'),
                fast_path=task.get('fast_path',[]),limits=task.get('avoid',[]))
            kind=result['task_group']['guide']['kind']
            if kind!='from_original_fast_path':
                ref={'from_original_summary':'record.summary',
                     'from_original_breakthroughs':'record.task.breakthroughs'}[kind]
                result['guide'].update(projection=kind,excerpt_from=ref)
        idx=self.selected_steps(ident)
        source=self.method_source(ident)
        guide=source.partition(':')[-1] if source in self.guide_methods else None
        need=[('guide-id',guide)]if guide else [('case',ident)]
        result['methods']=self.render(idx,route,need=need,max_count=6)
        if ident in self.scopes:
            scope=self.scopes[ident]
            result['scope']={k:v for k,v in scope.items()if v}
            result['method_calls']=[dict(arguments=dict(name=n))for n in scope['preferred_methods']]
        if 'related_active_guides'in result:
            related=set()
            pointer=ident
            while pointer in self.data and pointer not in related:
                related.add(pointer)
                pointer=self.data[pointer].get('origin',{}).get('supersedes_case')
            result['related_active_guides']=[self.group_card(g['id'],g,route)for g in result['related_active_guides']
                                               if related.intersection(self.guide_cases.get(g['id'],()))]
        if result.get('method_calls'):
            refs=[c['arguments']['name']for c in result['method_calls']]
            keep=unique_names(refs,{k:self.items[self.by_name[k]] for k in refs if k in self.by_name})
            result['method_calls']=[dict(where(n,route)) for n in keep]
        # Only on an explicit case/Guide read. This is a link to a
        # different owner's example, never evidence about the current run.
        earlier=related_implementations(self,ident,idx)
        if earlier:
            # Expand only on an actual entry read. Revalidate against the
            # original stage resolver. Keep the older use distinct.
            shown=self.render(earlier,route,max_count=2,ranked=True)
            examples=[{k:v for k,v in row.items() if k not in ('tags','matched_tags','functions','skills','codes')}for row in shown if row.get('kind')!='unavailable']
            if examples:
                result['earlier_same_task']=dict(source='prior cases, bind current inputs',
                    available=len(earlier),examples=examples)
        if idx and guide:result['find_steps']='task-tag:guide-id:'+guide+'|layer:method'
        elif idx and result.get('task_group'):result['find_steps']='task-tag:case:'+result['task_group']['experience']
        return result
    def retrieve(self,need,negative=(),*,tolerant=False,scope=None):
        if not need:return [],[]
        def posting(pair):
            if pair[0]=='guide-id':return self.guide_methods.get('task-guide:'+pair[1],set())
            exact=self.by_tag.get(pair,set())
            return exact | self.step_aliases[pair].keys() if pair in self.step_aliases else exact
        hit=set.intersection(*(posting(c)for c in need))
        banned=pol.excludes(need,negative)
        for p in banned:
            hit.difference_update(self.by_tag.get(p,()))
            if self.step_aliases:hit.difference_update(self.step_aliases.get(p,()))
        missing=[]
        if tolerant and not hit:
            # Partial matching never broadens a stage, item/side constraint or direction.
            soft={p for p in need if p[0]=='work-kind'}
            hard=set(need)-soft
            if hard and soft:
                nearby=set.intersection(*(posting(c) for c in hard))
                for p in banned:
                    nearby.difference_update(self.by_tag.get(p,()))
                    if self.step_aliases:nearby.difference_update(self.step_aliases.get(p,()))
                missing=sorted(nearby,key=self.rank)[:3]
        if scope:hit={i for i in hit if self.items[i]['scope']==scope}
        return sorted(hit,key=self.rank),missing
    def distinct(self,indices,*,variants=False):
        seen=set()
        for i in indices:
            item=self.items[i]
            if not eligible(item):continue
            if i in self.previous and not variants:continue
            key=(item['scope'],item['key']if variants else item.get('method_family')or item['key'])
            if key in seen:continue
            seen.add(key);yield i
    def case_link(self,cases,need):
        # The link identifies the requested case, not the first importer.
        # Never attach an unrelated case to a recommendation or change its job.
        if len(cases)==1:return cases[0] if cases[0] in self.data else None
        exact=next((v for k,v in need if k=='case'),None)
        if exact:
            requested=exact if exact.startswith('task-case:') else 'task-case:'+exact
            if requested in self.data and requested in cases:return requested
        group=next((v for k,v in need if k=='group'),None)
        guide=next((v for k,v in need if k=='guide-id'),None)
        linked=self.guide_cases.get('task-guide:'+guide,()) if guide else ()
        available=[c for c in cases if c in self.data]
        if group:
            available=[c for c in available if self.by_group.get(c)==group] or available
        if linked:
            available=[c for c in available if c in linked] or available
        return next((c for c in available if c not in self.gone),available[0] if available else None)
    def render(self,indices,route,need=(),max_count=5,ranked=False):
        out=[]
        variants=any(k in ('method-group','case') for k,v in need)
        for n in self.distinct(indices if ranked else sorted(indices,key=self.rank),variants=variants):
            item=self.items[n]
            if not eligible(item):continue
            name=item['name']
            info={k:item[k]for k in ('name','title','tags','scope','kind','when','limit','functions','outputs','python','signature','example','request','select','input_handles','tool','codes','skills','phase','based_on')if item.get(k)}
            refine(info,item,index=self)
            if item['kind']=='procedure' and info.get('tool')=='compare_operation_control_windows':
                # Historical comparison actions were withdrawn. Keep the note discoverable.
                info.pop('tool',None)
            if n in self.previous:info['historical']=True
            if item.get('original_job_only'):
                info['origin_note']='Retained case script with verified inputs and output. No new owner endorsement.'
            if item.get('method_family')and not variants:
                code=ft.digest([ROLE,item['method_family']])[:24]
                count=sum(1 for _ in self.distinct(self.variants[code],variants=True))
                if count>1:info.update(variants=count,expand='task-tag:method-group:'+code)
            info['layer']='general'if item['scope']=='general'else'case-method'
            if item.get('cases'):
                field='source_case'if any(k=='guide-id'for k,v in need)else'case'
                info[field]=self.case_link(item['cases'],need)
            if need:
                matched=set(need)&self.method_tags[n]
                if self.step_aliases:
                    matched.update(self.step_aliases[p][n] for p in need if n in self.step_aliases.get(p,()))
                info['matched_tags']=pol._tags(matched)
            if item['kind']=='script':
                try:
                    spec=jobs.load(name)
                    if not spec or spec.get('legacy_scope'):raise ValueError('Missing original request')
                    # Never trust an index alone for executable binding.
                    if ft.signature(spec)!=item['key'] or spec.get('stage')not in (None,ROLE):raise ValueError('Changed stage or program')
                    entry=pol.job_offer(spec)
                    prompt=pol.methods([dict(title=item['title'],reuse_entry=entry,stage=ROLE)])
                    if not prompt:continue
                    for k,v in prompt[0].items():
                        if k not in ('tags','when','limit','title'):info[k]=v
                    info['tool']='run_case_skill'
                    info['code_files']=[name]
                except (ValueError,OSError,KeyError,TypeError,jobs.ToolFeedbackError)as exc:
                    info.update(kind='unavailable',error=str(exc)[:110])
            elif item['kind']=='installed':info['tool']='run_case_skill'
            elif item['kind']=='template':
                try:invocation(info)
                except (ValueError,OSError,KeyError,TypeError,jobs.ToolFeedbackError)as exc:
                    info.update(kind='unavailable',error=str(exc)[:110])
            if item['kind'] in ('procedure','template','script'):info['open']=where((info.get('case') or info.get('source_case') or name) if name.startswith('case-operation:')else name,route)
            out.append(info)
            if len(out)>=max_count:break
        return out

_CACHE=None
def view(data,root=None):
    global _CACHE
    heads=tuple(stamp(h)for h in jobs.homes(root))
    sig=(heads,tuple(data),os.environ.get('DEX_RUA_KINEMATIC_LIBRARY')if KIN else None)
    if _CACHE is None or _CACHE[0]!=sig:_CACHE=(sig,Index(data,heads))
    return _CACHE[1]

LAYERS={'case':'case','经验':'case','案例经验':'case','案例':'case','experience':'case','1':'case','一':'case',
        '2':'guide','二':'guide','guide':'guide','指南':'guide','案例指南':'guide','案例guide':'guide',
        '3':'general','三':'general','通用':'general','通用方法':'general','general':'general','skill/code':'general',
        '案例专用':'case-method','专用':'case-method','case-method':'case-method','子方法':'method','方法':'method','method':'method'}
def parse(query):
    filters=[];level='';history=False
    for clause in query.split('|'):
        k,_,v=clause.partition(':')
        if not pol.facet(k)or not pol.slug(v):raise ValueError('Use facet:value pairs linked by |.')
        raw,value=pol.slug(k),pol.slug(v)
        if pol.both_hands_action(raw,value):
            filters.append(('hand-coordination','bilateral'))
            k,v='operation-element','withdraw'
        k,v=mapping((k,v))
        # A short search facet can denote a primitive. An explicit task key remains exact.
        if raw in ('动作','操作','基础动作','原子操作','primitive-action') and value in pol.SPELLING['operation-element']:
            k='operation-element';v=pol.term(k,value)
        if raw in ('问题','异常','失败模式','fault','issue','symptom') and value in pol.SPELLING['failure']:
            k='failure';v=pol.term(k,value)
        if k in ('layer','level','层级','层'):
            value=LAYERS.get(v)
            if not value or level and value!=level:raise ValueError('Choose one of case, guide, general, case-method, method.')
            level=value
        elif k=='view' and v in ('history','历史'):history=True
        else:
            k={'形式':'format','任务组':'group','案例':'case'}.get(k,k)
            if k=='format':v={'代码':'code','技能':'skill','函数':'python'}.get(v,v)
            if k=='case':v=v.removeprefix('task-case:')
            filters.append((k,v))
    return list(dict.fromkeys(filters)),level,history

def ids_for(data,terms,filters,idx):
    def values(k,v):
        if k=='group':return {r for r,g in idx.by_group.items()if g==v}
        if k=='case':
            cid='task-case:'+v
            return ({cid}|set(idx.by_guide.get(cid,())))if cid in data else set()
        return terms.get((k,v),set())
    return set.intersection(*(values(k,v)for k,v in filters))if filters else set(data)
def merge(first,more,limit):
    out=[];seen=set()
    for row in [*first,*more]:
        key=row.get('name')
        if key in ('installed:kinematic-workbench','installed:review-native-transition'):key=(key,(row.get('request')or{}).get('operation'))
        if not key or key in seen:continue
        seen.add(key);out.append(row)
        seen.update(row.get('codes',[]));seen.update(row.get('skills',[]))
        if len(out)>=limit:break
    return out
def search(data,query,card,route,start,root):
    filters,level,history=parse(query)
    idx=view(data,root)
    _,terms,rank=pol._fast_tags(data,history=history)
    candidates=ids_for(data,terms,filters,idx)
    if not history:candidates.difference_update(idx.gone)
    atom_only=level in ('method','case-method','general')or any(k in ('format','scope','method-group') for k,v in filters)or (
        not level and any(k=='case'for k,v in filters))
    if atom_only:candidates.clear()
    if level=='case':candidates={i for i in candidates if data[i]['kind']=='case'}
    if level=='guide':
        candidates={i for i in candidates if data[i]['kind']=='guide'}
        actual=[v for v in filters if v[0] not in ('case','group')]
        projs=set.intersection(*(idx.derived.get(p,set())for p in actual))if actual else set(idx.by_group)
        projs&=ids_for(data,terms,[p for p in filters if p[0]in('case','group')],idx)
        for i in projs:
            if (data[i]['kind']=='case' and record_allowed(data[i]['origin'])
                    and not any(k not in idx.gone for k in idx.by_guide[i]) and _guide_kind(data[i])):
                candidates.add(i)
    if not history:candidates.difference_update(idx.gone)
    ranked=sorted(candidates,key=lambda n:(0 if data[n].get('origin',{}).get('family_tx')else 1,rank.get(n,9),-bool(idx.by_case[n]),n))
    if not history:
        seen=set();ordered=[]
        for ident in ranked:
            key=idx.by_group[ident]
            if key in seen:continue
            seen.add(key);ordered.append(ident)
    else:ordered=ranked
    page=[]
    for ident in ordered[start-1:start+5]:
        row=data[ident];hit=card(row,route=route)
        if row['kind']=='case':
            if hasattr(te,'_case_usefulness'):
                usable,negative=te._case_usefulness(row)
                hit.update(actionable_experience=usable,counterexample=negative)
            if ident not in idx.gone and not history:pol.offer_archived(hit,row,root)
        hit=tune(hit,idx,route,projection(root),historic=history,level=level)
        if ident in idx.gone:hit['historical']=True
        page.append(hit)
    which_scope={'case-method':'case','general':'general'}.get(level)
    if level in ('case','guide') or history:eligible=[]
    elif filters:eligible=idx.retrieve(filters,scope=which_scope)[0]
    else:eligible=sorted((n for n,m in enumerate(idx.items)if which_scope in (None,m['scope'])),key=idx.rank)
    steps=list(idx.distinct(eligible,variants=any(k in ('case','method-group') for k,v in filters)))
    visible=steps[start-1:start+5];direct=idx.render(visible,route,filters,max_count=6)
    linked=compact_methods(pol.methods(page),root)if not history and not atom_only else[]
    for itm in linked:itm['case_match']=pol._tags(filters)
    if linked and steps:
        # Case citations stay in matches. A Code link to a Skill already
        # paged under this query must not take another tested step's place.
        def identity(n):
            row=idx.items[n]
            return row['scope'],row.get('method_family') or row['key']
        listed={identity(n) for n in steps}
        linked=[m for m in linked if m['name'] not in idx.by_name or
                identity(idx.by_name[m['name']]) not in listed][:6-len(direct)]
    if atom_only:
        # For an explicit layer all hits are independently addressable.
        page=[dict(id=m['name'],kind=m['kind'],title=m['title'],**({'open':m['open']}if 'open'in m else{}))for m in direct]
    methods=merge(direct,linked,6)if atom_only or (direct and any(k in ('operation-element','subject','work-kind')for k,v in filters))else merge(linked,direct,6)
    total=len(steps)if atom_only or not ordered else len(ordered)
    span=max(total,len(steps))
    result=dict(tag=query,filters=filters,matches=page,methods=methods,total=total,
                groups=len(ordered),records=len(ranked),method_count=len(steps),next_start=start+6 if start+5<span else None)
    if not page and not methods and not level and filters and start==1 and not history:
        result.update(pol.related(filters,data,card,route,root,terms,rank))
    if not page and not methods and level in ('','general','method') and filters and start==1 and not history:
        analogs=shape_analogy(idx,set(filters),route,scope=which_scope)
        if analogs:result['related_methods']=analogs
    _explicit_examples(result.get("methods"))
    return result

def shape_analogy(idx,need,route,negative=(),*,scope=None):
    # An unspecified cup may share a cylindrical contact problem. Never infer
    # that its dimensions, hand, role or the operation direction are interchangeable.
    if {v for k,v in need if k=='object-name'}!={'cup'}:return []
    if not any(k=='operation-element' and v in {'brace','hold','grip','pinch'}for k,v in need):return []
    queries=set(need)-{('object-name','cup'),('subject','hand')}
    hits,_=idx.retrieve(queries|{('object-type','cylindrical-vessel')},negative,scope=scope)
    ids=[n for n in hits if not slot_rank(idx.items[n]) and idx.items[n]['kind']=='script']
    matches=idx.render(ids,route,need,max_count=2)
    for c in matches:
        c.update(missing_tags=pol._tags({('object-name','cup')}),use='Shape analogy only. Select the actual current vessel and contact geometry.')
    return matches

_WORKBENCH_EXAMPLES={
    'contacts_at':"pairs=contacts_at(p['model'],events,t_s,other_geom=pad,object_id=oid)  # exact recorded sample\n# events is contact_events.npz of this probe, or events from probe_station_reader. rows include object_geom, normal_force_n and event_indices.",
    'relative_errors':"err=relative_errors(t,actual_a,actual_b,target_a,target_b)  # matched xyz+wxyz samples, A in B frame\npeak=err['position_m']['peak']",
    'recorded_probe':"p=recorded_probe(result,object_id=oid)\nrow=p['gt']['objects'][oid]  # result is mounted probe result.json",
    'object_gt': "gt=object_gt(model,poses,bindings,object_ids=[oid],position_threshold_m=tol_m)\nrow=gt['objects'][oid]  # first_position_exceedance; add relative_pairs=[(oid,other)] for pair GT",
    'residual_wrench': "z=residual_wrench(points_m,inward_normals,mu,center_m,[*force_N,*torque_Nm],normal_caps_N)\nfeasible=z['discretized_model_feasible']  # None means unknown\nmoment_gap=z.get('torque_residual_norm_Nm')",
    'nearest_material_surface': "surface=nearest_material_surface(model,data,geom_id,world_point)  # mesh normals are not measured contact normals",
    'pose_errors': "row=gt['objects'][oid]\nsummary=pose_errors(gt['time_s'],row['actual_xyz_wxyz'],row['target_xyz_wxyz'])",
    'contact_series': "import numpy as np\ne=contact_series(contact_events_path)\nhand=np.char.startswith(e['group'].astype(str),side+'_')\nhit=(e['object_id']==oid)&hand&(e['normal_force_n']>0)\nsamples=e['sample'][hit];links=model.geom_bodyid[e['other_geom_id'][hit]]\nloads=e['normal_force_n'][hit]  # sum by sample, hand body",
    'measure_support_windows': "loads=measure_support_windows(probe['trace'],[dict(object_id=oid,window_s=w) for w in windows])  # hand peaks span the probe",
    'first_load_loss': "loss=first_load_loss(probe['trace'],object_id=oid,group=measured_group,threshold_N=threshold_N,window=window_s)",
    'summed_wrench': "t,w=summed_wrench(probe['trace'],groups=groups,object_id=oid,window=window_s)\nforce_N=w[:,:3]; moment_about_com_Nm=w[:,3:]",
    'material_station_series': "points=material_station_series(model,poses,stations=[dict(geom=pad,local_m=point)],relative_body=object_body,window=window_s)\nt=points['time_s']; local=points['relative_m'][:,0]  # FK only, check actual contact separately",
    'source_wrench': "p=probe; m=p['model']  # interior index of the primary free body\nif p['object_id']!=p['trace']['target']:raise ValueError('Use the measured target')\nestimate=source_wrench(m,m.body(p['body']).id,p['errors']['target_body_xyz_wxyz'],p['time_s'],interior,p['rows'][interior])  # estimate only",
    'follow_gt': "from agent_retarget.rua.library_physics import selected_parent\nat=selected_parent(record['model'],reference,initialization)\n# Carry loaded hand_geom/local_m/object_local_m from probe_station_reader to chosen later k.\nedits,fit=follow_gt(record,oid,at,side=side,digits=digits,include_wrist=use_wrist,anchors=[(k,stations)],window_s=window_s,end=end_mode)  # retain or return\n# Optional export on this same parent: native_workbench_edits.write_waypoint_control_edits(inputs,output,phase_ids,edits)",
    'sim_frame': "frame=sim_frame(model,poses,k,bodies=[object_body],hands=[side])\nrecorded=frame['solver_endpoint']  # archived effort fields only; missing is unknown",
    'surface_series': "surface=surface_series(model,poses,object_body,[pad],window=window_s)\ngap=surface['gap_m'][:,0]  # FK, verify load separately",
    'guide_grip': "correction=guide_grip(record,oid,side=side,window=window_s,gain=gain,max_move_m=bound_m,blend_s=blend_s)\n# On the exact applied parent: native_workbench_edits.write_applied_edits(inputs,output,phase_ids,correction)",
    'gt_material_correction': "fit=gt_material_correction(record['model'],record['qpos'][k],parent_at(record['time_s'][k]),record['gt']['objects'][oid],k,actuators=channels,stations=stations)"}



def _explicit_examples(cards):
    """Use the existing tested snippets on explicit tag/name requests too."""
    if ROLE!='reference.native_operation':return
    for card in cards or ():
        if card.get('kind')!='python':continue
        old=str(card.get('example') or '').strip()
        if old and (not old.startswith('#') or '\n' in old):continue
        fn=card['name'].rsplit('.',1)[-1]
        if fn in _WORKBENCH_EXAMPLES:card['example']=_WORKBENCH_EXAMPLES[fn]

def _physical_question(query,*,has_draft=False,has_probe=False):
    """D search hints only. No candidate, hand, segment, threshold or source selection."""
    q=str(query).casefold()[:1300]
    def has(pattern):return bool(re.search(pattern,q))
    if not q or has(r'^(?:task-|workbench:|agent_retarget\.)'):return ()
    if has(r'\b(?:work-kind|subject|object-name|object-type|operation-element|hand-coordination|technique|failure|grasp|wrist):|/inputs/|\b(?:load(?:ing)? (?:a |an |the )?(?:model|file|method)|failed to load|clock alignment)\b'):return ()
    # Preserve timing/retraction, hand-reference, clearance and interference lookups.
    if has(r'原手|原人手|手部\s*gt|手腕.{0,8}关节角|回撤|撤离|撤手|后退|退开|收手|净空|碰撞(?!体)|穿入|穿透|干涉|扭力扳手|\b(?:hand gt|original hand|retract\w*|withdraw\w*|timing|clearance|collision\w*|penetration)\b'):return ()
    # Remove explicit exclusions, leaving other clauses on the original retrieval path.
    q=te.method_evidence_question(q)
    probe=has(r'短窗|探针|试控|\b(?:probe|trial window)\b')
    draft=has(r'草稿|\bdraft\b')
    replay=has(r'复演|回放|重放|\breplay\b')
    # A script written for one archive type must not silently assume another.
    if probe+draft+replay>1:return ()
    # Only a verified same-phase receipt disambiguates an unnamed measurement.
    # A saved-pose reconstruction is a different question.
    measured=probe or (has_probe and not (has_draft or draft or replay or te.skip_method_probe(query)))
    loss=has(r'掉(?:下|回|落|了)|脱手|脱落|托不住|失(?:去)?(?:托|支撑|承托)|没(?:有)?托住|还(?:留|搁|在).{0,6}(?:桌|台|架)|\b(?:unload\w*|fall(?:s|ing)?|fell|drop(?:s|ped)?|lost support)\b')
    load=has(r'受力|施力|推力|合力|接触力|用力|托住|使上劲|发力|承力|夹力|握力|载荷|掌.{0,3}(?:兜|托)|\b(?:forces?|loads?|carry weight|loaded|bearing|support(?:ing)?|opposition|held)\b')
    if measured or draft or replay:
        load=load or has(r'有载|无载|带载|卸载|法向力|负载|压紧力|承重|承托|支撑|吃力|担重|指力|指.{0,4}压住|哪.{0,3}手.{0,6}(?:握持|握住)')
    hold=has(r'抓|握|捏|夹持|接触点|腕指|指尖|手指|拇指|食指|\b(?:grasp\w*|grip\w*|hold\w*|pinch\w*|fingers?|thumb|contact points?)\b')
    drive=has(r'推进|接着|继续|保(?:住|持|留)|沿用|走下去|一起走|带着|换向|反向|下一段|不动前面|局部(?:改|调)|\b(?:continue|through|preserve|carry|maintain|keep|retain)\b')
    edit=has(r'局部.{0,4}(?:控制|修改|修订)|调.{0,4}指|改.{0,4}(?:腕|指)|加强|压向|动一下|纠正|\b(?:correct|adjust|revise)\b')
    turn=has(r'旋转|拧|转|扭|角度|\b(?:turn|spin|rotat)')
    pair=has(r'相对|一块|跟着|一起|同步|随动|连着|带着.{0,4}(?:壳|底座|本体|瓶身)|共转|\b(?:relative|together|along with|with the|follow\w*)\b')
    slip=has(r'滑移|打滑|往下滑|滑动|滑脱|在滑|面滑|滑了|溜走|窜了|接触点相对|切向速|\b(?:slip\w*|slid(?:e|ing|es)|tangential (?:velocity|motion|speed))\b')
    torque=has(r'力矩|扭矩|扭力|力臂|\b(?:torque\w*|moments?(?! (?:the|when|of time)\b)|wrench\w*)\b')
    # Contact capacity, measured wrench and required wrench are different questions.
    # Friction or mass alone (including "center of mass") do not identify a target.
    balance=has(r'补(?:足|齐|上)|力矩缺口|残差力矩|摩擦锥|能否平衡|承力余量|(?:接触|材料|法向|摩擦).{0,16}(?:可行|足够|足以)|\b(?:feasib\w*|deficit|residual|suffice|supply|deliver enough|generate enough|balance|friction cones?)\b')
    surface=has(r'接触|摩擦|法向|材料面|受力上限|\b(?:normals?|caps?|friction|contacts?|patch(?:es)?|cones?)\b')
    # Sufficiency must describe force capacity, not evidence count or available motion.
    physical=r'(?:力矩|扭矩|扭力|推力|夹力|握力|抓力|法向力|作用力|合力|承力|摩擦(?:力|系数)?|接触力|载荷|受力)'
    capacity=has(
        physical+r'(?:现在|到底|还|是否|已经|上限|大小|\s){0,3}(?:够不够|够用|不够|够了?[吗么嘛]|足不足|足够|够[大高]|足以)'
        r'|(?:够不够|足够|充足|不足)[大高]?的?'+physical+
        r'|(?:可以|能否|能不能|可否|能)(?:提供|施加|传递|产生|支撑|平衡|实现|抵消)[^。；，、？！,!?;]{0,12}?'+physical+
        r'|(?:摩擦系数|接触上限).{0,4}需要多[大高]'
        r'|(?:摩擦|接触|指尖|指腹|材料面)[^；，。,.!?]{0,9}(?:实现|产生|传递|承受|提供)(?:目标|所需)的?'+physical+
        r'|\b(?:enough|sufficient|insufficient|adequate)(?:\s+(?:net|grip|normal|contact|frictional|applied))*\s+(?:torque|force|moment|wrench|friction|grip strength)\b'
        r'|\b(?:torque|force|friction|wrench|grip strength)\s+(?:(?:is|be|was|still|not|large|strong|high)\s+){0,3}(?:enough|sufficient|adequate|insufficient)\b'
        r'|\b(?:can|possible to)\b[^,.?!]{0,32}\b(?:produce|generate|transmit|provide|meet|handle|sustain|supply|maintain)\b.{0,20}\b(?:torque|force|load|wrench|moment)\b')
    # "What wrench is required?" asks for demand. "Given these contacts,
    # is that demand achievable?" asks for capacity, even with the target first.
    capability=has(r'能否|能不能|能达成|可否|可不可以|可达|能实现|能达到|可实现|达不达得到|达不到|能做到|满足不了|满足得了|能给出|最大(?:合力|扭矩|力矩|推力)|能力上限|极限力矩|是否(?:可以|能|满足|实现|可行)|缺多少|余量|够用'
                   r'|\b(?:achiev\w*|attain\w*|feasible|reali[sz]able|(?:can |can \w+ (?:\w+ ){0,2})?(?:be )(?:met|reached|generated|achieved|realized|realised|supplied)|capacity|maximum (?:feasible )?(?:torque|moment|wrench|load)|within (?:the )?(?:force )?limits?)\b')
    geometry=has(r'(?:接触|指腹|指尖|摩擦|法向)(?:面|几何|法线|力|点|能力|上限|约束|参数|位置|系数|锥)?|(?:力|载荷)上限|\b(?:contacts?|patches|normals?|friction\w*|fingertips?|grip|pinch|force (?:limits?|caps?))\b')
    if capability and (torque or load) and (geometry or hold) and not has(r'测量精度|传感器|采样(?:率|精度)|估计精度|误差上限|分辨率|准确率|\b(?:accuracy|resolution|sensors?|sample rate|sample size)\b'):
        capacity=True
    if capacity and not has(r'哪(?:个|根|只|些)(?:手|指|脚)|哪(?:个|一)接触|\b(?:which|whose) (?:finger|hand|digit|point|contact)|够不够(?:准|精确)|\b(?:torque|moment|force|wrench|friction)\s+(?:samples?|measurements?|data|recordings?|logs?|sensor|traces?|readings?)\b'):
        constrained=has(r'腕关节|手腕|驱动器|电机|马达|\b(?:joint|actuator|motor|wrist)\b')
        if constrained and not surface:return ('probe_trace.sim_frame',)
        if (probe or draft or (torque and not surface)) and not replay:
            evidence='library_physics.body_load' if draft else 'probe_trace.summed_wrench'
        else:evidence='contact_diagnostics.nearest_material_surface'
        return ('contact_diagnostics.residual_wrench',evidence)
    if balance and (surface or torque or load):
        return ('contact_diagnostics.residual_wrench','contact_diagnostics.nearest_material_surface')
    if not torque and has(r'摩擦系数.{0,3}(?:多少|数值|取值)|(?:查|看|读|获取).{0,8}摩擦系数|\b(?:coefficient of friction|friction coefficient)\b'):
        return ('probe_trace.sim_frame',)
    actual=has(r'实测|实际|记录|测到|测得|施加|产生|\b(?:measured|recorded|observed|exerted|produced|actual|logged)\b')
    target=has(r'(?:需(?:要)?|要)(?:多大|多少|的力)|目标受力|(?:目标|所需|需求).{0,4}(?:力|扭)|(?:估算|估计|计算).{0,6}所需|\b(?:required|desired|target (?:force|wrench|moment|torque)|needed|(?:load|force|wrench|moment|torque) should)\b')
    if not actual:
        target=target or torque and has(r'\b(?:estimate|calculate|compute|infer|derive|target)\w*\b.{0,40}\b(?:source|gt|demonstration)\b|(?:从|按|依据|根据)\s*(?:源运动|物体\s*gt|gt).{0,10}(?:估算|计算|反算|求|推算)')
        target=target or has(r'多大.{0,4}力|(?:gt|目标轨迹|源运动).{0,12}(?:质量|加速度|惯量|重力)|\b(?:inertia|acceleration|gravity)\b.{0,24}(?:gt|trajectory|reference)\b')
    motion=has(r'跟不上|追不上|偏(?:了|差|离)|落点|转少|歪了|滚远|轨迹.{0,5}目标|跟.{0,5}慢|fall(?:s|ing)? behind|off target|drift|depart\w* from|tracking error|leave the .{0,14}path')
    if has(r'轨迹|姿态|物体|杯|瓶|试管|笔|勺|夹爪|trajectory|object|track') and has(r'过冲|跑偏|偏离|偏得|偏移|没动|往下掉|够不着|不同步|跑出去|overshoot|undershoot|stray|stays put|barely moves|does not move|won.t move'):
        motion=True
    if target and actual and torque and has(r'对比|比较|一起看|同时看|\b(?:compare|versus|vs\.?|side by side)\b') and not (draft or replay or has(r'关节|机构|铰链|约束|手腕|\b(?:hinge|constrained|articulated|joint|wrist)\b')):
        return ('probe_trace.summed_wrench','operation_recipe.source_wrench')
    if target and (torque or load):
        if draft or replay or has(r'关节|机构|铰链|约束|腕.{0,2}力矩|手腕|\b(?:hinge|constrained|articulated|joint|wrist)\b'):
            return ('probe_trace.sim_frame','probe_trace.object_gt')
        return ('operation_recipe.source_wrench','probe_trace.sim_frame')
    if torque:
        # Independent replay endpoints alone do not measure the actual torque.
        if replay:return ()
        if measured:return ('probe_trace.summed_wrench','probe_trace.contact_series')
        return ('probe_trace.summed_wrench','library_physics.body_load') if not draft else ('library_physics.body_load','probe_trace.recorded_draft')
    if hold and (edit or drive and not (motion or load or slip)):
        if replay:return ('probe_trace.object_gt','joint_control.gt_material_correction')
        return ('library_physics.follow_gt','joint_control.guide_grip' if not edit else 'joint_control.gt_material_correction')
    # A grasp already bearing force can be the input to an edit. Words
    # like "loaded" do not turn that request into a load measurement.
    if measured and not (edit or torque or slip) and has(
            r'接触(?:对|面|几何体|面名|斑块)|哪.{0,6}碰撞体|具名.{0,6}接触|(?:哪|哪个|对应|最大).{0,5}指段'
            r'|\b(?:locate|list|show|identify|find|which|what|name|report|strongest|peak)\b.{0,64}\b(?:contact pairs?|geom(?:etry)? pairs?|contact surfaces?|contacting faces?|contact patches)\b'):
        return ('probe_trace.contacts_at','library_physics.probe_station_reader')
    if probe and not replay and not draft and has(r'哪些?(?:个|一对|个实际)?(?:接触面|接触对|碰撞体)|接触的.{0,5}(?:具名|材料面|几何体)|(?:具名|受力).{0,6}接触对|(?:实测|实际).{0,12}(?:接触对|接触面编号)|\b(?:which|name|identify|recover|resolve|map|find)\b.{0,46}\b(?:geometry|geom|geoms|pairs?|surfaces?|contacting faces?)\b') and not (edit or torque):
        return ('probe_trace.contacts_at','library_physics.probe_station_reader')
    if not replay and (hold or has(r'\b(?:hand|pads?|wrist|digits?|station|stations|grasp|fingertips?|index|distal|phalanges|palm)\b|掌|指|腕')) and not has(r'^\s*(?:只看|判断|核验|检查|分析|查明|测量|查看|说明|对比|定位|比较|计算|诊断|多少|是不是|有无|是否|when|how|why|which|what|did|does|is|are|verify|confirm|measure|test|analyse|analyze|audit|diagnose|check|assess|inspect|compare|trace|screen|estimate|compute|identify|find|look|report|evaluate|validate|quantify|detect|determine|sample|map|read|bound|reconstruct)\b|只(?:测|查|看)|\?'):
        if has(r'(?:保留|保持|稳住|沿用|继续|带着).{0,20}(?:抓|握|捏|夹|受力|承力|接触).{0,22}(?:推进|带到|下一|提起|移动|跟随|对准|转动|转过去|拔|抬|放到)|(?:拟合|构造|调整|修改|修订|延续|解出).{0,16}(?:手|腕|指|握持|控制)|\b(?:fit|re-?center|transport|reposition|pivot|move|advance|restore|construct|drive|extend|blend|shift|steer|offset|optimi[sz]e|rotate|translate|retarget|carry|draw|lift|guide|bend|curve|curl|nudge|stabili[sz]e)\b.{0,75}\b(?:hand|loaded|fingers?|pads?|thumb|grip|grasp|pinch|bearing|digits?|palm|wrist|index|station|stations|contact|controls?|joints?|material|actuators?|trajectory|jacobian)\b|\b(?:preserve|keep|retain|use|continue|with)\b.{0,88}\b(?:loaded|bearing|grip|grasp|opposition|contact|wrist|squeeze|pinch)\b.{0,75}\b(?:advance|carry|transport|into|through|along|lift|aim|drive|stroke|press|regrasp|correct|pivot|move|recenter|raise|shift|turn|push|rotate|draw|align|tilt)\b'):
            return ('library_physics.follow_gt','joint_control.gt_material_correction' if draft or has_draft and not probe else 'library_physics.probe_station_reader')
    # A turn can be the task. It need not be the requested measurement.
    location=has(r'相对(?:位置|位移|平移)|(?:中心|质心|原点|位置|位移|平移).{0,18}(?:误差|偏|距离)|\b(?:positional?|displacement|translation(?:al)?|cent(?:re|er))\s+(?:error|drift|deviation|difference)s?\b')
    counterpart=pair or has(r'坐标(?:系|中|下)|对件|参考系|\b(?:counterpart|local coordinates|body frame|frame of)\b')
    angle=has(r'偏航|转角|角(?:度|误差|位移|偏差)|相对(?:旋转|转动)|\b(?:yaw|angle|angular|rotational error)\b')
    # A registered object's pose in another object's frame is not a hand FK
    # problem. Leave hand relations, slip, timing and control choices alone.
    pose_pair=has(r'相对(?:的)?(?:三维|空间)?(?:位姿|姿态|平移|位移)|(?:位姿|姿态).{0,12}(?:误差|偏差|偏移|gt)|\b(?:poses?|orientation|translation|position(?:al)?)\b')
    spatial_pair=has(r'相对|对件|坐标系|参考系|\b(?:relative|with respect to|frame of|in (?:the )?\w+ frame)\b')
    if (replay and not (load or loss or hold or slip or edit or angle)
            and (spatial_pair or has(r'\bin (?:the )?[\w ]{1,34} coordinates\b|坐标[系下中]'))
            and has(r'体原点|相对位置|相对位移|原点位移|移动了|移动多少|位置变化|\b(?:origins?|positions?|displacements?|translation|how far)\b')
            and not has(r'质心|重心|姿态|旋转|相机|标定|目标位置|误差|\b(?:goal|gt|target pose|deviation|errors?|cent(?:er|re) of mass|com|camera|pixels?|orientation)\b')):
        return ('probe_trace.material_station_series','probe_trace.state_samples')
    if (ROLE=='reference.native_operation' and spatial_pair and not slip and (pose_pair or has(r'\byaw\b'))
            and not has(r'手|掌|指|腕|夹爪|相机|镜头|标定|人像|视角|\b(?:hands?|gripper|fingertips?|fingers?|thumb|wrist|palm|camera|calibration|viewpoint)\b')):
        if has(r'\byaw\b|偏航') and not location:
            return ('library_physics.signed_pair_yaw','probe_trace.object_gt')
        if draft or (has_draft and not (probe or replay)):
            return ('library_physics.relative_peak','probe_trace.recorded_draft') if location or has(r'峰值|最大|平移|\b(?:peak|translation)\b') else ('probe_trace.recorded_draft','probe_trace.object_gt')
        if probe:return ('probe_trace.recorded_probe','probe_trace.object_gt')
        return ('probe_trace.object_gt','probe_trace.relative_errors')
    if location and counterpart and not slip:
        if draft or (has_draft and not (probe or replay)):
            return ('library_physics.relative_peak','library_physics.signed_pair_yaw' if angle else 'probe_trace.recorded_draft')
        if not angle and not has(r'质心|重心|\b(?:cent(?:er|re) of mass|com)\b'):return ('probe_trace.object_gt','probe_trace.pose_errors')
    if turn and pair:
        return ('library_physics.signed_pair_yaw','probe_trace.object_gt') if has(r'盖|瓶|cap|bottle|yaw|偏航') else ('probe_trace.object_gt','library_physics.signed_pair_yaw')
    if slip:return ('probe_trace.material_station_series','probe_trace.surface_series')
    if motion:return ('probe_trace.object_gt','probe_trace.pose_errors')
    if loss or load:
        fingers=has(r'鱼际|拇|指|掌|digit|thumb|finger|palm|pinch') or (measured and has(r'左手|右手|双手|握持手|手对|手最后|哪只手|两手|\bhands?\b(?!-free)'))
        if fingers and not draft and not replay:
            return ('probe_trace.contact_series','probe_trace.measure_support_windows' if measured else 'library_physics.replay_load_intervals')
        if replay:
            if has(r'实测|实际采集|不要重建|\b(?:measured|recorded|not reconstructed)\b'):return ('probe_trace.sim_frame',)
            return ('library_physics.replay_load_intervals',)
        if draft:return ('library_physics.body_load','probe_trace.recorded_draft')
        if measured:return ('probe_trace.first_load_loss' if loss else 'probe_trace.measure_support_windows','probe_trace.summed_wrench')
        return ('probe_trace.first_load_loss' if loss else 'probe_trace.measure_support_windows','library_physics.replay_load_intervals')
    return ()


def _physical_cards(idx,request,route,wants,negative,omit,limit,query):
    # Reuse existing stage-local catalog entries and all normal availability checks.
    if re.search(r'no (?:net )?torque (?:about|around)|没有(?:产生)?(?:扭矩|力矩)',str(query),re.I):
        negative=negative-{('subject','torque')}
    avoid=pol.excludes(wants,negative)
    ids=[]
    for helper in request:
        name='agent_retarget.rua.'+helper
        i=idx.by_name.get(name)
        if i is None or i in idx.previous or name in omit:continue
        row=idx.items[i];tags=idx.method_tags[i]
        if slot_rank(row)>0 or any(k=='object-name' and (k,v)not in wants for k,v in tags):continue
        if row['kind']=='python' and eligible(row) and not avoid.intersection(tags):ids.append(i)
    result=idx.render(ids,route,wants,max_count=limit,ranked=True) if ids else []
    _explicit_examples(result)
    if request==('probe_trace.material_station_series','probe_trace.state_samples'):
        for row in result:
            if row['name'].endswith('.material_station_series'):
                row['example']=("from agent_retarget.rua.probe_trace import state_samples\n"
                    "poses=state_samples(archive,nq=model.nq,times_s=[start_s,end_s],source_clock=True)\n"
                    "z=material_station_series(model,poses,stations=[dict(body=body,local_m=[0,0,0])],relative_body=other)\n"
                    "p=z['relative_m'][:,0]; delta_m=p[-1]-p[0]  # report z['time_s'] (nearest recorded endpoints)")
                row['when']='Compiled body names in the same replay. Change local_m for a material point. FK at saved poses only, no inferred load.'
            if row['name'].endswith('.state_samples'):
                row['example']="poses=state_samples(archive,nq=model.nq,window=(start_s,end_s),source_clock=True)  # every recorded sample inside the source window"
    pair_call=any(m in request for m in ('probe_trace.relative_errors','library_physics.relative_peak','library_physics.signed_pair_yaw')) or request in (('probe_trace.recorded_draft','probe_trace.object_gt'),('probe_trace.recorded_probe','probe_trace.object_gt'))
    for item in result:
        if pair_call and ROLE=='reference.native_operation':
            call={'object_gt':'gt=object_gt(model,poses,bindings,object_ids=[oid,other],relative_pairs=[(oid,other)])',
                  'recorded_probe':"p=recorded_probe(result,object_id=oid,relative_to=other)\ngt=p['gt']",
                  'recorded_draft':"r=recorded_draft(archive,relative_pairs=[(oid,other)])\ngt=r['gt']"}.get(item['name'].rsplit('.',1)[-1])
            if call:item['example']=call+"\npair=gt['relative_pairs'][oid,other]  # position_error_m and rotation_error_deg in other frame"
        if item['name'].endswith('.sim_frame') and re.search(r'复演|回放|重放|replay',str(query),re.I):
            item['when']='Saved replay endpoints can expose recorded solver fields if available. Per-contact loads are unknown without measured contact evidence. Reconstructed loads are estimates.'
    return result



def python_card(name):
    """Resolve only published Workbench functions. Never import a caller-supplied module."""
    if name.startswith('agent_retarget.'):
        names=[name]
    else:
        names=[r['name']for r in builtins()if r['kind']=='python'and r['name'].endswith('.'+name)]
        if len(names)!=1:return None
    idx=view(te.catalog())
    i=idx.by_name.get(names[0])
    if i is None or i in idx.previous or idx.items[i]['kind']!='python':return None
    rows=idx.render([i],'operation',max_count=1,ranked=True)
    if not rows or rows[0].get('name')!=names[0]:return None
    row=dict(rows[0])
    short=names[0].rsplit('.',1)[-1]
    _explicit_examples([row])
    row['usage']='Import in a Workbench program. You can adapt the call or use inspect.getsource('+short+') there.'
    return row


def suggest(query,data,root,route,previous):
    wants=set(lang.concepts(query));negative=set(lang.concepts(query,negative=True))
    if 'methods'in previous:previous['methods']=compact_methods(previous['methods'],root)
    hinted=_physical_question(query)
    if not wants and not hinted:return previous
    idx=view(data,root)
    ids,adjacent=idx.retrieve(wants,negative,tolerant=True)
    if ids:
        ready=idx.render(ids,route,wants,max_count=3)
        base=previous.get('methods')or[]
        primary=not base or bool(ready and any(idx.items[n].get('engineering_qualified') for n in ids[:1])) or (any(k in ('subject','work-kind')for k,v in wants) and not any(k=='object-name'for k,v in wants))
        previous['methods']=merge(ready if primary else base,base if primary else ready,4)
    elif adjacent and not previous.get('methods'):
        partial=[]
        for n in idx.distinct(adjacent):
            item=idx.items[n];known=idx.method_tags[n]
            partial.append(dict(name=item['name'],title=item['title'],matched_tags=pol._tags(wants&known),
                  missing_tags=pol._tags(wants-known),use='analogy, inspect applicability to your current selection'))
        if partial:previous['related_methods']=partial
    if hinted or not ids or any(k=='subject' for k,v in wants) or (any(k=='operation-element'for k,v in wants) and any(k=='object-name'for k,v in wants)):
        focused=focus_cards(idx,query,route,hinted=hinted)
        if focused:previous['methods']=merge(focused,previous.get('methods',[]),4)
    if not ids and not previous.get('methods') and not previous.get('related_methods'):
        # Preserve hand count, directions, named objects and exclusions. A script
        # for the right movement may be helpful even if the exact symptom is new.
        core={(k,v)for k,v in wants if k not in ('work-kind','failure','technique')}
        if core and core!=wants and any(k=='operation-element'for k,v in core):
            nearby=idx.retrieve(core,pol.excludes(wants,negative))[0]
            distinct=(n for n in idx.distinct(nearby) if not slot_rank(idx.items[n]))
            partial=[]
            for n in distinct:
                row=idx.items[n];tags=idx.method_tags[n]
                partial.append(dict(name=row['name'],title=row['title'],matched_tags=pol._tags(tags&wants),
                   missing_tags=pol._tags(wants-tags),open=where(row['name'],route),use='related operation only, adapt to the missing condition'))
                if len(partial)==2:break
            if partial:previous['related_methods']=partial
    # Earlier lexical retrieval can match a word in a reason even when its
    # lost input artifact or its object belongs to an entirely different job.
    if not ids and ('object-name','cup')in wants:
        options=shape_analogy(idx,wants,route,negative)
        if options:
            previous['related_methods']=options
            if 'methods' in previous:
                previous['methods']=[c for c in previous['methods'] if c.get('name')in idx.by_name and
                    ('object-name','cup')in idx.method_tags[idx.by_name[c['name']]] and
                    not slot_rank(idx.items[idx.by_name[c['name']]])]
    return previous

def collapse(data,ranked,limit,route):
    seen=set();out=[]
    for score,ident,entry in ranked:
        group=ft.display_key(data[ident])
        if group in seen:continue
        seen.add(group);out.append(dict(entry,group=group))
        if len(out)>=limit:break
    return out


# Stage-specific fingerprints of methods that require the old loose-material
# layout. A key covers file contents, literal arguments, output contract
# and role. A renamed alias shares the same scope. Explicit reads are kept.
_LEGACY_MATERIAL = frozenset()

def eligible(row):
    return (not row.get('negative') and not row.get('superseded_only')
            and row.get('quality')!='reference' and row.get('key') not in _LEGACY_MATERIAL)

def _method_title(s):
    # Preserve directions, digits, object IDs and meaningful punctuation.
    # The text supplied by a user can be a displayed title or a hyphenated slug.
    text=lang.unicodedata.normalize('NFKC',s).casefold()
    return re.sub(r'[\s_]+|(?<=[a-z])-(?=[a-z])',' ',text).strip(' \t。.')

def named_method(data,query,root,route):
    """An explicit lookup may repeat an advertised title. Stay within the current method index."""
    term=_method_title(query)
    if not term:return
    idx=view(data,root)
    if not hasattr(idx,'method_titles'):
        names=defaultdict(list)
        for i,m in enumerate(idx.items):
            if i in idx.previous or not eligible(m):continue
            ident=m['name']
            title=m.get('title') or ''
            labels=[ident,title]
            if ident.startswith('workbench:'):
                labels.append(re.sub(r'-[a-f0-9]{16}$','',ident[10:]))
            elif m['kind']=='python':labels.extend((ident.rsplit('.',1)[-1],'.'.join(ident.split('.')[-2:])))
            for label in dict.fromkeys(labels):
                key=_method_title(label)
                if not key or (label!=ident and '.'not in key and ' 'not in key and not re.search(r'[\u3400-\u9fff]{5}',key)):continue
                if not names[key]or names[key][-1]!=i:names[key].append(i)
        idx.method_titles=names
    hits=idx.method_titles.get(term)
    if not hits and idx.step_aliases and (' ' in term or re.search(r'[\u3400-\u9fff]{5}',term)):
        # An exact alias is a lookup, never a new implicit stage task or a new label.
        present=[key for key in idx.step_aliases if key[0] in ('technique','hand-coordination','grasp','wrist',
                  'contact','failure') and _method_title(key[1])==term]
        if len(present)==1:
            alias,=present
            if alias not in idx.by_tag and not any(_method_title(p[1])==term for p in idx.by_tag):
                alias_hits=[i for i in idx.step_aliases[alias] if i not in idx.previous and eligible(idx.items[i])]
                if len(set(idx.step_aliases[alias].values()))==1:
                    cards=[x for x in idx.render(alias_hits,route,need=present,max_count=4) if x['kind']!='unavailable']
                    if cards:
                        return dict(query=query,matched_method_alias=True,methods=cards,query_tags=pol._tags(present),
                                    active_guides=[],analogical_guides=[],similar_cases=[],archive_cases=[],analogical_cases=[])
    if not hits:return
    # One public entry per method family. A previously signed case, a different
    # mount or a similarly named function never authorizes selecting a parent.
    cards=[x for x in idx.render(hits,route,max_count=4)if x['kind']!='unavailable']
    if cards:
        return dict(query=query,matched_method_title=True,methods=cards,query_tags=[],
                    active_guides=[],analogical_guides=[],similar_cases=[],archive_cases=[],analogical_cases=[],
                    note='Matched by method name. Use the current selection. Check the stated physical assumptions.')


def related_title(result,query,data,root,route):
    """At most one labelled analogy for a distinctive fragment shared by one method."""
    if result.get('related_methods') or ':'in query:return
    text=_method_title(query)
    if re.search(r'\b(?:not|without|ignore|except|none|never|no)\b|不需要|不要|排除|无需|别用|不含|忽略',text):return
    wanted=lang.title_words(text)
    if len(wanted)<3 or lang.concepts(query,negative=True):return
    idx=view(data,root)
    if not hasattr(idx,'title_terms'):
        terms=defaultdict(set)
        for i,m in enumerate(idx.items):
            if not m['name'].startswith('workbench:') or i in idx.previous or not eligible(m):continue
            for token in lang.title_words(_method_title(m.get('title') or '')):terms[token].add(i)
        idx.title_terms=terms
    hits=set.intersection(*(idx.title_terms.get(w,set())for w in wanted))
    if len(hits)!=1:return
    i,=hits
    tags=idx.method_tags[i];need=set(lang.concepts(query))
    if pol.excludes(need)&tags:return
    if any(k in ('hand-coordination','wrist','operation-direction') and (k,v)not in tags for k,v in need):return
    # The title can describe an object which was present in the task but was
    # not itself the primary label of the method. Keep such a hit analogical.
    objects={v for k,v in need if k=='object-name'}
    if objects and not objects.issubset({v for k,v in tags if k=='object-name'}):
        if not any(objects.issubset(pol.presets(idx.data[c]['origin']).get('object-name',()))
                   for c in idx.items[i].get('cases',()) if c in idx.data):return
    if any(m.get('name')in idx.by_name and idx.items[idx.by_name[m['name']]]['key']==idx.items[i]['key']for m in result.get('methods',())):return
    cards=idx.render([i],route,need)
    if not cards or cards[0]['kind']=='unavailable':return
    cards[0].update(missing_tags=pol._tags(need-tags),use='Similar method title. Check the physical assumptions and adapt the example before use.')
    result['related_methods']=cards

def scoped_inputs(result,bench=None,*,inputs=None,root=None):
    """Adapt displayed choices only. Never mutate a stored method, original invocation or already filled object map."""
    if (result.get('historical_scope') or result.get('status') in ('historical_exact_case','historical_exact_guide')
            or result.get('historical') or result.get('counterexample')):
        return inputs
    cards=[m for k in ('methods','related_methods') for m in result.get(k,()) if (m.get('request')or{}).get('objects')]
    links=[r for r in (result,*result.get('matches',())) if
           ((((r.get('reuse_entry')or{}).get('arguments')or{}).get('request')or{}).get('objects'))]
    if not cards and not links and not result.get('matched_method_title'):return inputs
    if inputs is None:
        try:inputs=getattr(bench,'named_inputs',bench.inputs)() if bench is not None else {}
        except (OSError,ValueError,KeyError,TypeError):return {}
    mounts=ft.mount_digests(inputs,live=True)
    if not mounts or not any('model.mjb' in m and m['model.mjb'] for m in mounts.values()):return inputs
    records=projection(root)
    for card in result.get('methods',()) if result.get('matched_method_title') else cards:
        info=records.get(card.get('name'))
        if info and eligible(info):ft.show_binding(card,info,mounts)
    for r in links:
        old=r['reuse_entry'];args=old['arguments']
        active={'request':args['request']}
        info=records.get(args.get('name'))
        if not info or not eligible(info) or r.get('historical') or r.get('counterexample'):continue
        ft.show_binding(active,info,mounts)
        if active.get('same_object_ids'):
            chosen=dict(args)
            if active.get('request'):chosen['request']=active['request']
            else:chosen.pop('request')
            r['reuse_entry']=dict(old,arguments=chosen,same_object_ids=active['same_object_ids'])
    return inputs

def project_page(method,inputs):
    # A read method can share an immutable archive entry with a subsequent call.
    # Adapt both displayed copies together without changing the source or the method cache.
    from .operation_skill_library import project_invocation_card
    page=dict(method)
    if page.get('reuse_entry'):scoped_inputs(page,inputs=inputs)
    card=project_invocation_card(page,inputs)
    return page,card

def named_inputs(result,bench,root=None):
    """Attach only verified current input information. Do not suggest substitutes for an exact title."""
    scoped_inputs(result,bench,root=root)
    return dict(query=result['query'],methods=[{k:v for k,v in m.items()if k in
                ('name','tool','request','select','input_handles','python','code_files','phase','open')}for m in result['methods'][:2]],
                current_methods=[],similar_cases=[],active_guides=[])

class _PublishedMethods(dict):
    """A short view of alternatives for this immutable catalog generation."""
    def variants_by_family(self):
        if not hasattr(self,'_expansions'):
            members={}
            for row in self.values():
                family=row.get('method_family')
                if family and eligible(row):
                    members.setdefault((row['scope'],family),set()).add(row['key'])
            self._expansions={key:dict(variants=len(values),expand='task-tag:method-group:'+ft.digest([ROLE,key[1]])[:24])
                              for key,values in members.items()if len(values)>1}
        return self._expansions

def method_expansions(names,root=None,*,records=None):
    """List variants of a recommended method. No switch of source, use or authority."""
    if records is None:records=projection(root)
    if not isinstance(records,_PublishedMethods):return {}
    out={}
    for name in names:
        row=records.get(name)
        if not row or not row.get('method_family') or not eligible(row):continue
        code=(row['scope'],row['method_family'])
        if (values:=records.variants_by_family().get(code)):
            out[name]=dict(values)
    return out

def expose_alternatives(rows,records=None):
    if not rows:return rows
    extra=method_expansions((r['name']for r in rows),records=records)
    return [dict(r,**extra[r['name']])if r['name']in extra else r for r in rows]

def rank_matches(rows,limit):
    """Group after relevance ordering, so a less common variant can be the best hit."""
    if not rows or not any(row['name'].startswith('workbench:')for row in rows):return rows[:limit]
    records=projection()
    selected=set(unique_names([row['name']for row in rows],records)[:limit])
    result=[]
    for row in rows:
        if row['name'] not in selected:continue
        result.append(row);selected.remove(row['name'])
        if not selected:break
    return expose_alternatives(result,records)


def projection(home=None):
    # One in-memory view per immutable stage head. Never follow another stage's aliases.
    roots=jobs.homes(home)
    if not roots:return {}
    from .library_catalog import state
    return _published_projection(tuple((stamp(root),state(root))for root in roots))

@lru_cache(maxsize=2)
def _published_projection(heads):
    from .library_catalog import bulk
    result=_PublishedMethods();current={}
    for (root,head),state in heads:
        result.update(frozen(root,head))
        if state is None:continue
        # Only the small incremental entries contain per-owner method records.
        current.update({k:v for k,v in (bulk(root,0)or{}).items()if v.get('origin',{}).get('family_tx')})
    known=_known_groups(result.values()) if current else {}
    hidden=pol.retired(current)
    def identity(item):
        return item['scope'],item['key']
    guides={r['origin']['family_tx']:k for k,r in current.items() if k not in hidden and r['kind']=='guide'}
    rows=[(cid,_owner_method(step,known,r['origin'])) for cid,r in current.items() if r['kind']=='case'
          for step in r['origin'].get('method_index',())]
    live={identity(row) for k,row in rows if k not in hidden}
    active_jobs={row['_owner_job'] for k,row in rows if k not in hidden and row.get('_owner_job')}
    replaced=_superseded_jobs(current,hidden,rows)
    def obsolete(key,step):
        job=step.get('_owner_job')
        return key in hidden and (identity(step)in live or job in active_jobs or (key,job)in replaced)
    # Keep each actual address ahead of a cross-reference to it. An exact
    # case read uses by_case; a shared address keeps its independent use.
    for key,step in sorted(rows,key=lambda x:(x[0] not in hidden,obsolete(*x),x[1]['scope']=='general')):
        case=current[key]
        superseded=obsolete(key,step)
        item=dict(step,superseded_only=superseded)
        if step.get('_owner_job') and key not in hidden:
            item.update(_owner_case=key,_owner_guide=guides.get(case['origin']['family_tx']))
        for name in dict.fromkeys([step['name'],*step.get('codes',()),*step.get('skills',())]):
            if name in result:
                prior=result[name]
                if key in hidden and (superseded or not _shared_alias(step,prior)):continue
                if name!=step['name'] and not _shared_alias(step,prior) and not (
                        prior.get('superseded_only') and step.get('_owner_job')
                        and prior.get('_owner_job')==step['_owner_job']):continue
            result[name]=dict(item,name=name)
    return result

def code_owner(spec,root):
    """Add the current applicable step to an exact Code read. Never relabel the archived Job."""
    m=projection(root).get(spec['id'],{})
    ref=m.get('_owner_job')
    if not (ref and m.get('_owner_case') and m.get('_owner_guide') and eligible(m)
            and ref[2]==spec['id'] and ref[3]==ft.signature(spec)
            and ref[4:]==tuple(spec['receipt'].get(k)for k in ('job','request_sha256','result_sha256'))):return
    case=te.catalog(root).get(m['_owner_case'],{})
    selected=case.get('origin',{}).get('confirmed_use') or {}
    for step in (selected,*(selected.get('steps')or())):
        if step.get('job')==m['job']:
            return dict(case=m['_owner_case'],guide=m['_owner_guide'],scope=m['scope'],tags=m['tags'],
                        title=m['title'],when=step.get('when')or m.get('when'),limit=step.get('limit')or m.get('limit'))

def unique_names(names,records):
    """Preserve the cited address, but show only one entry per eligible implementation."""
    seen=set();answer=[]
    for name in names:
        info=records.get(name,{}) if isinstance(name,str) else {}
        if not eligible(info):continue
        k=info.get('method_family') or info.get('key')or str(name)
        if k in seen:continue
        answer.append(name);seen.add(k)
    return answer

def browsing(entries):
    if not entries:return entries
    records=projection()
    if not records:return entries
    ordered=sorted(entries,key=lambda name:(records.get(name,{}).get('kind')=='procedure',quality_rank(records.get(name,{})),slot_rank(records.get(name,{})),name))
    return {k:entries[k]for k in unique_names(ordered,records)}

def slot_rank(item):
    if item.get('guide_from_candidate'):return 0
    n=item.get('external_slots') or 0
    if item.get('history_slots'):
        n-=len({i for i in item['history_slots'] if type(i)is int and 0<=i<n})
    if not n:return 0
    return 1 if len(item.get('feeds',()))>=n else 2
def quality_rank(item):
    return {'preferred':0,'ordinary':1,'adapt':2,'reference':3}.get(item.get('quality'),1)

def refine(row,info,*,index=None,records=None):
    """Add brief actionable differences only. Full adaptation instructions stay on explicit read."""
    if not info:return row
    if e:=info.get('worked_example'):
        ref=e['code']
        n=index.by_name.get(ref) if index is not None else None
        sample=index.items[n] if n is not None else (records or {}).get(ref)
        if sample and eligible(sample):
            row['worked_example']=dict(code=ref,relation=e['relation'])
        else:row.pop('worked_example',None)
    if info.get('quality'):row['quality']=info['quality']
    if info.get('scene_choices'):
        row['check_on_change']=list(dict.fromkeys([*row.get('check_on_change',()),*info['scene_choices']]))
    # Evidence imported by an archived program is never supplied from the old owner.
    if ROLE=='reference.native_operation':
        needs=[alias for suffix,alias in (('current_draft','draft'),('retained_draft','retained_draft'),
            ('replay','current replay'),('parent_replay','parent replay'))
            if info.get('requires_'+suffix)]
        if info.get('requires_probe') and 'probe' not in row.get('select',()):needs.append('probe')
        if needs:row['needs_current_evidence']=needs
    if info.get('method_family'):
        row['method_family']=info['method_family']
        if records is not None and row.get('name'):
            row.update(method_expansions([row['name']],records=records).get(row['name'],{}))
    if info.get('adapt')and info.get('quality')=='adapt':row['adapt']=info['adapt']
    if slot_rank(info)==2:
        row['requires_selection']='Use current artifacts for unlinked inputs in request.inputs. No historical output is mounted.'
    if info.get('history_slots'):
        row['replay_input']=('Current public GT and matching measured loads. Select object or windows with request.replay_evidence.'
                             if info.get('history_support') else 'Current trial GT. Existing public fields are bound automatically.')
    if info.get('guide_from_candidate'):
        row['guide_input']='Use candidate_id directly or use a current reference.npz Job for input 0.'
    if info.get('feeds'):
        row['feeds']=info['feeds'][:4]
        row['input_example']='request.inputs={"'+str(info['feeds'][0]['slot'])+'":{"job":previous["job"]}}'
    if info.get('control_output_option'):
        # Remains a suggestion. The caller must choose the actual control parent.
        row['control_output_option']=dict(request={'control_output':info['control_output_option']},select='control_reference')
    return row

def compact_methods(rows,root=None,*,exclude=(),owner=None):
    if not rows:return []
    records=projection(root)
    result=[];seen=set()
    def group(v):
        r=records.get(v,{})
        return r.get('method_family')or r.get('key')or v
    seen.update(group(m)for m in exclude if m)
    for item in rows:
        name=item['name']
        meta=records.get(name,{})
        # One address may have both a shared role and a private role in
        # another group. Apply the selected case before collapsing aliases.
        if meta.get('_owner_job'):
            cited=item.get('case') or item.get('source_case')
            if cited and cited not in (meta.get('_owner_case'),meta.get('_owner_guide')):
                idx=view(te.catalog(root),root)
                if cited in idx.data and cited not in idx.gone:
                    meta=next((idx.items[i]for i in idx.selected_steps(cited)
                               if idx.items[i]['name']==name and idx.items[i].get('_owner_job')),meta)
            if owner is not None and (meta['scope']=='case' or item.get('scope')=='case'):
                uid=meta['_owner_job'][1]
                if not uid or owner.get('source_id')!=uid:continue
        k=group(name)
        if name in ('installed:kinematic-workbench','installed:review-native-transition'):k=(name,(item.get('request')or{}).get('operation'))
        if not eligible(meta):continue
        slot=None
        if k in seen:
            # An explicit same-source case tag can arrive behind the generic
            # owner shortcut. It replaces only that exact duplicate.
            if not (owner and item.get('matched_tags') and meta.get('_owner_job')
                    and meta['scope']=='case' and owner.get('source_id')==meta['_owner_job'][1]):continue
            slot=next((i for i,m in enumerate(result) if not m.get('matched_tags')
                       and group(m['name'])==k and _shared_alias(records.get(m['name'],{}),meta)),None)
            if slot is None:continue
        seen.add(k)
        item=dict(item)
        if (meta.get('kind')=='script' and meta.get('owner_confirmed') and
                name.startswith(('workbench:','task-code:')) and 'select' in item and
                item.get('kind','script')=='script' and item.get('tool','run_case_skill')=='run_case_skill'):
            # A direct owner shortcut can win over the search result. Keep
            # the same address and edit entry as the verified search card.
            item.update(kind='script',tool='run_case_skill',code_files=[name])
            item.setdefault('open',where(name,'prelude' if ROLE=='reference.scene_completion' else 'operation'))
        # An exact owner record already carries the method's own title, use
        # and scope under its Skill and Code addresses. Leave the task and
        # Guide intact. A task with five actions does not describe one script.
        if meta.get('quality') or meta.get('owner_confirmed'):
            for field in ('when','limit','title'):
                if meta.get(field):item[field]=meta[field]
        if meta.get('owner_confirmed') and meta.get('tags'):
            item['tags']=list(meta['tags'])
        card=refine(item,meta,records=records)
        if slot is None:result.append(card)
        else:result[slot]=card
    return result


def tune(hit,idx,route,records,*,historic=False,level=''):
    """Keep raw records on explicit read, but use the same quality rules in every recommendation."""
    if hit.get('id') not in idx.data:return hit
    ident=hit['id']
    hit=idx.group_card(ident,dict(hit),route,level=level)
    if historic:return hit
    for field in ('skills','preferred_methods'):
        if field in hit:hit[field]=unique_names(hit[field],records)
    if hit.get('counterexample') or ident in idx.gone or not record_allowed(idx.data[ident]['origin']):
        for key in ('skills','preferred_methods','retained_code','reuse_entry'):hit.pop(key,None)
        return hit
    # If the first archived program was superseded, do not send an execution
    # shortcut for it; preserve the original immutable citation in "record".
    if hit.get('reuse_entry'):
        name=hit['reuse_entry'].get('arguments',{}).get('name')
        if not eligible(records.get(name,{})):hit.pop('reuse_entry')
    if 'retained_code' in hit:
        refs=idx.data[ident]['origin'].get('task_code_ids',[])
        ref=next(iter(unique_names(refs,records)),None)
        names=(hit.get('skills') or hit.get('preferred_methods') or [])
        if ref and ref in unique_names([*names,ref],records):
            hit['retained_code']=dict(code_files=[ref],open=where(ref,route))
        else:hit.pop('retained_code')
    return hit

def _only_generic(query,wants):
    """Generic operation verbs alone cannot explain an unrelated second subject in a sentence."""
    if not wants or ':'in query:return False
    if any(k!='work-kind'and(k!='subject'or v not in ('mechanism','actuator','initial-state')) for k,v in wants):return False
    t=query.casefold().strip()[:1300]
    if re.search(r'\b(?:poses?|joints?|grip|tool|contacts?|hand|wrist|grasps?|body|objects?|trajectory|material|clearance|surface|guides?|motion|robot|geometry|gripper|kinematic\w*|servo\w*|actuator\w*|collisions?|fingers?|digits?)\b|机械臂|关节|手|腕|指腹|执行器|运动学|接触|物体|腕指|轨迹|位姿|参考|几何|间隙|拘束|摩擦|驱动器|净空|碰撞',t):return False
    if re.search(r'\b(?:library|workbench|toolbox|analysis|computation|calculation)\b|查库|工作台|原子动作|复用|初始位姿|初态',t):return False
    # Exact function labels, short nouns, combinations of recognized labels and navigation phrases stay unchanged.
    rx,_=lang._tokens(False)
    t=rx.sub(' ',t)
    t=re.sub(r'\b(?:can|could|would|let|a|an|the|and|or|help|give|please|to|with|all|your|my|show|tell|look|up|me|I|we|you|how|do|what|is|are|have|for|of|on|in|by|search|find|check|method\w*|tools?|skills?|library|examples?|code|tags?|anything|related|similar|use|using|any|functions?|routines?|available|way|there|general|helper\w*|module\w*)\b|怎么|如何|可以|帮我|请|一下|我想|我要|之前|有没有|有关|相关|能不能|哪些|有什么|查找|查询|找|现有|已有|工具|通用|函数|能力|方法|调用|技能|库|代码|标签|案例|例子|和|或|的',' ',t)
    return len(re.findall(r'\b[a-z]{3,}\b',t))>=2 or len(re.findall(r'[\u3400-\u9fff]',t))>=4


def _unrelated(query):
    if re.search(r'\b(?:sim|mujoco|camera|frame|video|gt|mesh|probe|control|script|physics|scene|friction|object|torque|mass|force|load|replay|sensor|reference|support)\b|目标|脚本|工具|模型|候选|原片|相机|时钟|控制|刚体|场景|参考|仿真|物理|动力|语义|动作|材料|承托',query,re.I):return False
    if not _only_generic(query,lang.concepts(query)):return False
    return True

def narrow_lookup(result):
    """Don't elevate a single ambiguous word to a usable task match."""
    query=result.get('query','')
    _explicit_examples(result.get("methods"))
    if result.get('matched_method_title') or not query or ':' in query:return result
    if not _unrelated(query):return result
    for key in ('active_guides','similar_cases','analogical_guides','analogical_cases','archive_cases'):
        if key in result:
            result[key]=[x for x in result[key] if len(x.get('matched',{}).get('task_terms',()))>1 or x.get('matched',{}).get('task_label_terms')]
    if not result.get('similar_cases') and not result.get('active_guides'):
        result.pop('methods',None);result.pop('related_methods',None)
    return result

def arrange(result,data,root,route):
    idx=view(data,root)
    records=projection(root)
    seen=set()
    for field in ('active_guides','similar_cases','analogical_guides','analogical_cases','archive_cases'):
        rows=[]
        for row in result.get(field,()):
            ident=row.get('id');key=idx.by_group.get(ident,ident)
            if ident in idx.gone or key in seen:continue
            rows.append(tune(row,idx,route,records));seen.add(key)
        if field in result:result[field]=rows
    return result

def linked_code(hit,root,route,legacy):
    """Select the owner's steps. A UID alone can point at unrelated attempts."""
    if not hit.get('id'):return []
    data=te.catalog(root)
    row=data.get(hit['id'])
    if not row or hit.get('counterexample') or not record_allowed(row['origin']):return []
    names=hit.get('preferred_methods') or hit.get('skills') or []
    entry=(hit.get('reuse_entry')or{}).get('arguments',{}).get('name')
    if entry:names=[*names,entry]
    refs=row['origin'].get('task_code_ids')
    records=projection(root)
    if refs is not None:
        return [dict(id=k,open=where(k,route),code_files=[k],reason=records.get(k,{}).get('when','')[:120])
                for k in unique_names([*names,*refs],records) if k in refs and k in records and k not in names][:2]
    # Older schemas might only have an index by source. Preserve their use
    # while keeping them explicitly separate from the task's claimed steps.
    old=legacy()
    keep=unique_names([*names,*(r['id']for r in old)],records)
    return [dict(r,link_scope='same source, owner link unverified') for r in old if r['id']in records and r['id']in keep and r['id']not in names][:2]


def invocation(info):
    """Use each stage's existing verified launcher; copy only editable roles for a compact hit."""
    from .workbench_learning import read_project_skill
    from .operation_skill_library import project_invocation_card
    name=info['name']
    method=read_project_skill(name,1)
    refs={v[8:]:None for v in method.get('example_argv',()) if v.startswith('/inputs/')}
    # Do not treat a known mount name as proof of its current availability.
    card=project_invocation_card(method,refs)
    if not card or card.get('status')=='case_example' or not card.get('arguments_to_complete'):
        info['use']='Open the original example, check its inputs and adapt its code.'
        return
    args=dict(card['arguments_to_complete'])
    select={};aliases={}
    if ROLE=='reference.native_operation':
        from .workbench_learning import probe_mount_roles
        placeholders,aliases=probe_mount_roles(method)
        if placeholders or aliases:
            select['probe']={'preflight_id':'<trial parent>','probe_id':'<trial>'}
            role_values={k:v for k,v in args.get('role_values',{}).items()
                         if not isinstance(v,str)or v not in placeholders}
            if role_values:args['role_values']=role_values
            else:args.pop('role_values',None)
            info['bind_probe']=sorted(set((*placeholders.values(),*aliases.values())))
        if card.get('kind')=='construct_control':select['control_reference']='<chosen control parent>'
    for key,val in args.items():
        if key not in ('name','reason')and val:select[key]=val
    info.update(tool='run_case_skill',select=list(select),arguments=select,code_files=[name])
    if card.get('usage'):info['usage']=card['usage'][:280]
    required=[k for k in card.get('required_input_handles',())if k not in aliases]
    if required:info['auto_inputs']=required


# Free-text ranking is advisory only. Explicit task-tag queries remain an AND.
_BY_TASK={'work-kind':3,'operation-element':2,'object-name':4,'object-type':2,
          'subject':5,'wrist':4,'grasp':3,'hand-coordination':3,'technique':4,'failure':4}
_DISCOVERY={'read','measure','analyze','inspect','compare'}
_CONSTRUCT={'build','adjust','fit'}
def focus_rank(idx,wants,negative=(),omit=()):
    """Score from postings, without fetching scripts, resolving inputs or expanding all cards."""
    avoid=pol.excludes(wants,negative)
    subjects={v for k,v in wants if k=='subject'}
    work={v for k,v in wants if k=='work-kind'}
    names={v for k,v in wants if k=='object-name'}
    ask_measure=(bool(work&_DISCOVERY) or bool(subjects&{'torque','relative-pose','contact-load','mass','inertia','center-of-mass','clearance','collision','slip'})) and not work&_CONSTRUCT
    ask_build=bool(work&_CONSTRUCT)
    # A single generic verb is not a reason to displace precise task experience.
    actions={v for k,v in wants if k=='operation-element'}
    physical=bool(actions & {'brace','pinch','grip','hold','transfer','release','withdraw','regrasp','lift','press','twist','rotate','insert','extract','open','close','tighten','unscrew','pour'})
    focused=physical and bool(names or len(actions)>1)
    if not subjects and not focused and not any(k in ('failure','wrist','technique','grasp')for k,v in wants):return []
    if subjects=={'hand'} and not work and not focused:return []
    banned={n for tag in avoid for n in idx.by_tag.get(tag,())}
    scores=defaultdict(float)
    for k,v in sorted(wants):
        weight=_BY_TASK.get(k,1)
        if k=='subject' and v in ('pose','hand','contact','motion','geometry','finger','control','wrist'):weight=2
        for i in idx.by_tag.get((k,v),()):scores[i]+=weight
    result=[]
    for i,score in scores.items():
        if i in banned or i in idx.previous or score<3:continue
        m=idx.items[i]
        if m['name'] in omit or m['kind']=='procedure' or not eligible(m) or slot_rank(m)>0:continue
        tags=idx.method_tags[i]
        contact=any(('operation-element',a)in tags for a in actions)
        if subjects and not any(('subject',v)in tags for v in subjects):
            # The word "hand" alone is already implied by an explicit grasp operation.
            if subjects!={'hand'} or not contact:continue
        if focused and contact:score+=3
        if focused and not contact and subjects<={'hand'}:continue
        if focused and names and not any(('object-name',v)in tags for v in names) and not subjects-{'hand'}:continue
        if names:
            found={v for k,v in tags if k=='object-name'}
            if found and not found&names:continue
        if any(('subject',a) in tags and a not in subjects and b in subjects
               for a,b in (('draft','probe'),('probe','draft'))):continue
        if 'draft'in subjects and 'probe'not in subjects and m.get('requires_probe'):continue
        if 'probe'in subjects and 'draft'not in subjects and m.get('requires_draft'):continue
        kinds={v for k,v in tags if k=='work-kind'}
        if ask_measure and 'build' in kinds and not kinds&_DISCOVERY:continue
        if ask_build and kinds&_CONSTRUCT:score+=4
        if ask_measure and kinds&_DISCOVERY:score+=2
        constructor=m.get('control_constructor')or m.get('control_output_option')
        if ask_measure and (constructor or 'control_edits.json' in (m.get('outputs')or())):continue
        if (m.get('requires_replay')or m.get('requires_parent_replay')) and 'replay'not in subjects:
            if subjects&{'draft','probe'}:continue
            score-=5
        if m.get('requires_probe',0)>1 or m.get('requires_draft',0)>1:score-=6
        if 'probe'not in subjects and m.get('requires_probe'):score-=3
        if 'draft'not in subjects and m.get('requires_draft'):score-=3
        if m['kind']=='python' and ask_measure and 'control' in {v for k,v in tags if k=='subject'} and 'control'not in subjects and kinds&_CONSTRUCT:continue
        # Script tags may be a long list of incidental computations. Prefer a focused
        # implementation of the requested operation with a tested handoff.
        score-=min(5,len(tags-wants)*.24)
        if m.get('owner_confirmed'):score+=2
        if m.get('engineering_qualified'):score+=4
        if m['kind']=='installed':score+=4
        if m['kind']=='python':score+=3
        if m.get('specific_subject') and m['specific_subject'] not in subjects:score-=6
        if m.get('quality')=='preferred':score+=1
        if m.get('quality')=='adapt':score-=1
        if m.get('requires_probe') and 'probe' in subjects and m['kind']=='template':score+=3
        if score>2:result.append((-score,idx.rank(i),i))
    result.sort()
    return [n for _,_,n in result]

def focus_cards(idx,query,route,omit=(),limit=2,*,hinted=None):
    wants=set(lang.concepts(query));negative=set(lang.concepts(query,negative=True))
    requested=_physical_question(query) if hinted is None else hinted
    if requested:
        explicit=_physical_cards(idx,requested,route,wants,negative,omit,limit,query)
        if explicit:return explicit
    if ('failure','penetration')in wants:
        wants.remove(('failure','penetration'))
        wants.add(('subject','collision'))
    if ('failure','loss-of-support')in wants:wants.add(('subject','support'))
    if ':'not in query and _unrelated(query):return []
    hits=focus_rank(idx,wants,negative,omit)
    if not hits:return []
    # When both are relevant, offer a ready program and an editable numerical function.
    # No extra query is required. Keep original stage and physical choices explicit.
    best=idx.items[hits[0]]
    if best['kind']=='python':
        critical={t for t in wants if t[0]=='subject' and t[1]not in ('hand','geometry','pose','motion','control','contact')}
        other=next((i for i in hits[1:8] if idx.items[i]['kind']!='python' and
                    critical and critical<=idx.method_tags[i]),None)
        if other is not None and idx.items[other].get('quality')!='adapt':hits.remove(other);hits.insert(0,other)
    if ROLE=='reference.native_operation' and not any(idx.items[i]['kind']=='python'for i in hits[:limit]):
        tool=next((i for i in hits[limit:] if idx.items[i]['kind']=='python' and len(idx.method_tags[i]&wants)>=2),None)
        if tool is not None:hits.remove(tool);hits.insert(limit-1,tool)
    cards=idx.render(hits[:6],route,wants,max_count=limit,ranked=True)
    for c in cards:
        if c.get('retimed_request') and ('subject','draft')in wants and ('subject','probe')not in wants:
            q=c['retimed_request']
            if 'drafts'in q and not q.get('probes') and 'probe' in c.get('omit_when_retimed',()):
                for field in ('retimed_request','omit_when_retimed','probe','when_retimed'):c.pop(field,None)
                c.update(request=q,select=['request.'+k for k in q])
    return [c for c in cards if c['kind']!='unavailable']


"""Use verified task lineage for initial suggestions. It never grants permission to replace a task or execute a program."""
def initial_experience(context,results,route,root,bench):
    if (not results or context.get('task_experience') or context.get('method_focus') or context.get('task')
        or not (context.get('source_operation') or context.get('source_task') or context.get('source'))
        or context.get('input_mode')=='weak' or context.get('kinematic_input_mode')=='weak'):return results
    uid=pol.uid_of(dict(source_id=context.get('source_id')or context.get('original_source_id'),
                        owner_session=str(bench.root.parent)if bench is not None else''))
    if not uid:return results
    from . import task_experience as te
    data=te.catalog(root);idx=view(data,root)
    mode=context.get('input_mode')or context.get('kinematic_input_mode')
    hand=context.get('embodiment')
    own=pol.SOURCE[uid]
    q=results.get('query','')
    intent=set(lang.concepts(q))
    negatives=set(lang.concepts(q,negative=True))
    # A source annotation can describe multiple nodes. Do not derive method
    # capabilities from that list or from the presence of tools in the room.
    wanted=intent|{(d,v)for d,values in zip(pol.MANDATORY,own[:3])for v in values}
    avoid=pol.excludes(wanted,negatives)
    def allowed(c):
        o=data[c]['origin']
        return (c not in idx.gone and o.get('stage')==ROLE and record_allowed(o)
            and (not mode or o.get('input_mode') in (None,mode))
            and (not hand or o.get('embodiment') in (None,hand)))
    candidates=[]
    for cid in idx.by_source_task.get(own[3],()):
        if not allowed(cid):continue
        owner=data[cid]['origin']
        original=which(owner)
        guides=[g for g in idx.by_guide[cid] if g in data and allowed(g)]
        # A different task's guide cannot claim this example merely by citing it.
        guides=[g for g in guides if data[g]['origin'].get('family_tx')==owner.get('family_tx') and
                 (g in idx.scopes or which(data[g]['origin'])==original)]
        guide=next((g for g in guides if data[g]['origin'].get('confirmed_use')),None)
        ready=guide or cid
        steps=[]
        if not KIN:
            for n in idx.selected_steps(ready):
                method=idx.items[n];known=idx.method_tags[n]
                if (not eligible(method) or n in idx.previous or method['kind'] not in ('template','script') or
                    known&avoid or slot_rank(method)>0):continue
                if method.get('history_slots'):continue
                # A directly linked next step may depend on an experiment. Label its
                # real prerequisites even when the experiment has not run here yet.
                later=any(method.get('requires_'+k)for k in ('probe','draft','replay','parent_replay'))
                if later and ROLE!='reference.native_operation':continue
                operating={t for t in known if t[0]=='object-name'}
                if operating and original!=uid and not operating&wanted:continue
                attached=method.get('name')==((owner.get('reuse_entry')or{}).get('arguments')or{}).get('name')
                build=bool(method.get('control_constructor')or method.get('control_output_option'))
                peers=sum(_BY_TASK.get(k,1) for k,v in (wanted&known) if k!='work-kind')
                if not peers and not build and not attached and original!=uid:continue
                steps.append((not attached,not build if ROLE=='reference.native_operation'else False,later,-peers,idx.rank(n),n))
        rank=(not bool(guide),original!=uid,not bool(steps),not bool(owner.get('task_code_ids')),
              not bool(data[cid]['task'].get('fast_path')),not bool(owner.get('confirmed_use')),ready)
        candidates.append((rank,original,ready,steps))
    if not candidates:return results
    rank,origin,rid,steps=min(candidates,key=lambda x:x[0])
    entry=data[rid]
    if (entry['kind']=='case' and not steps and not entry['task'].get('fast_path') and not idx.by_case[rid]):return results
    item=tune(te.card(entry,route=route),idx,route,projection(root))
    if not pol.compatible(item,wanted,negatives):return results
    group=idx.by_group[rid]
    result=dict(results)
    for key in ('similar_cases','active_guides','analogical_cases','analogical_guides','archive_cases'):
        result[key]=[r for r in result.get(key,[])if idx.by_group.get(r.get('id'))!=group]
    target='active_guides' if entry['kind']=='guide' else 'similar_cases'
    result[target]=[item,*result[target]][:2]
    if KIN:return result
    # A same-task next step takes precedence over a word-level analogy.
    if steps:
        picks=[]
        limit=2 if ROLE=='reference.native_operation' else 1
        for row in idx.render([step[-1] for step in sorted(steps)],route,wanted,max_count=limit,ranked=True):
            if row.get('kind')=='unavailable':continue
            row['tested_uid']=origin
            row['case']=rid if entry['kind']=='case'else next((c for c in idx.guide_cases[rid] if c in data and which(data[c]['origin'])==origin),row.get('case'))
            row['match_basis']='prior step on same source'if uid==origin else'step of a matching task; adapt to this source'
            picks.append(row)
        if picks:
            rest=result.get('methods',())
            if ROLE=='reference.native_operation':
                # Avoid filling free space with e.g. a hinge analysis on a lamp-button task
                # just because both involve withdrawing a hand. Explicit searches stay broad.
                rest=[m for m in rest if m.get('case')==rid or any(
                    t.startswith(('object-name:','task-class:')) for t in m.get('matched_tags',()))]
            result['methods']=merge(picks,rest,4)
    return result

# Site-owned seed data is provided only in the hash-bound deployment build.
