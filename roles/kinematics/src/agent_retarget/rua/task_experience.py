"""Owner-authored task memories. Index/publish evidence; never decide physical action."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import re
import tempfile

SCHEMA='dex-task-experience-v1'
GENERIC_ACTIONS='pick place put close open move lift turn release carry hold remove insert pull draw pose placement'
STOP=set('a an the to in on of and or is be it at by for from with as then while this that both hand hands right left object objects action actual task example'.split())

def root_path():
    from .workbench_learning import project_skill_root
    root=project_skill_root()
    return root.parent/'task-experiences' if root is not None else None

def canonical(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def digest(data):return hashlib.sha256(data).hexdigest()

def _write(root, kind, data, *, _staging=False):
    body=dict(schema=SCHEMA,kind=kind,**data)
    name='task-'+kind+':'+digest(canonical(body))[:24]
    record=dict(body,id=name);raw=canonical(record)+b'\n'
    folder=Path(root)/(kind+'s');folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name.split(':',1)[1]+'.json')
    if path.is_file():
        if path.read_bytes()!=raw:raise ValueError('Task record identity differs')
    else:
        fd,tmp=tempfile.mkstemp(prefix='.task-',dir=folder)
        try:
            with os.fdopen(fd,'wb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            # Content-addressed immutable publication; simultaneous identical writes are harmless.
            if kind=='code':
                from .library_closeout import install_code
                install_code(Path(root),name,tmp,path,_staging)
            else:os.replace(tmp,path)
            from .library_closeout import sync_directory
            sync_directory(folder)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return dict(id=name,path=str(path),sha256=digest(raw))

FACET_ALIASES={
    'task':'task','operation':'task','semantic':'task','任务':'task','动作':'task',
    'primary-object':'primary-object','main-object':'primary-object','主操作物':'primary-object','主对象':'primary-object',
    'secondary-object':'secondary-object','counterpart':'secondary-object','functional-counterpart':'secondary-object','次要对象':'secondary-object','功能对件':'secondary-object',
    'object':'object','物体':'object','物品':'object','functional-relation':'functional-relation','physical-mechanism':'functional-relation','功能关系':'functional-relation',
    'contact':'contact','手物关系':'contact','geometry':'geometry','几何困难':'geometry','failure':'failure','failure-mode':'failure','失效模式':'failure',
    'technique':'technique','control':'technique','控制方法':'technique','embodiment':'embodiment','手型':'embodiment','input-mode':'input-mode','输入模式':'input-mode','phase':'phase','阶段':'phase'}
def normalize_tags(tags):
    out=[];seen={}
    for tag in tags:
        raw=tag['facet'].strip().casefold().replace('_','-')
        facet=FACET_ALIASES.get(raw,raw)
        value=' '.join(tag['value'].split())
        if not facet or not value:continue
        key=(facet,value.casefold())
        aliases=[' '.join(a.split()) for a in tag.get('aliases',[]) if a.strip()]
        if key in seen:
            old=seen[key];old['aliases']=list(dict.fromkeys(old.get('aliases',[])+aliases))[:8];continue
        row=dict(facet=facet,value=value)
        if aliases:row['aliases']=list(dict.fromkeys(aliases))[:8]
        out.append(row);seen[key]=row
    return out

def publish_case(root, *, task, walkthrough, summary, skills, origin):
    if root is None:raise ValueError('Project task experience library is unavailable')
    task=dict(task,tags=normalize_tags([*task.get('tags',[]),*([dict(facet='input-mode',value=origin['input_mode'])] if origin.get('input_mode') and len(task.get('tags',()))<24 else [])]))
    return _write(root,'case',dict(task=task,walkthrough=walkthrough,summary=summary,
        skills=skills,origin=origin))

def publish_task_code(root, *, source_id, job, request, receipt, scripts, result, note=None, remember_order=True, _staging=False):
    """Retain the owner's concrete useful solver code, not its large simulation inputs.
    Historical code is a source-specific worked example, not an executable current-case answer.
    """
    if root is None:raise ValueError('Project task experience library unavailable')
    if result.get('status')!='completed':raise ValueError('Choose an actually completed workbench job')
    code={}
    for name,path in scripts.items():
        raw=Path(path).read_bytes()
        if len(raw)>128000:raise ValueError('Retain a compact solver script, not a dataset')
        if digest(raw)!=request['code'][name]['sha256']:raise ValueError('Historical code bytes changed')
        code[name]=raw.decode('utf-8')
    argv=request.get('argv',[])
    from .library_jobs import inline
    if not code and inline(argv) is None:
        raise ValueError('Choose a historical job with actual solver code')
    if len(canonical(dict(code=code,argv=argv)))>256000:raise ValueError('Choose compact original solver code only')
    from .case_workbench import emitted_reference
    request=emitted_reference(request,result)
    record=_write(root,'code',dict(source_id=source_id,job=job,reason=request.get('reason'),
        **(dict(input_order=list(request.get('inputs',{}))) if remember_order else {}),
        source_stage='reference.kinematics',**{k:request[k]for k in ('declared_outputs','control_output','control_parent','timeout_s','scene_handle','kinematic_candidate','installed_prelude_check','shared_code','reused_job')if k in request},
        phase_id=request.get('phase_id'),argv=argv,scripts=code,inputs=request.get('inputs',{}),
        code_digests=request.get('code',{}),original_receipt=receipt,
        original_result={k:result[k] for k in ('status','elapsed_s','artifact_sha256','exit_code') if k in result},
        note=note,interpretation='Historical concrete solver and evidence. These case-specific values are not defaults; adapt the source and current model/GT, and validate actual effect. No original large input or replay is copied.'),_staging=_staging)
    # Small immutable, source-local metadata, never load every retained script to open one case.
    folder=Path(root)/'code-index'/digest(str(source_id).encode())[:24];folder.mkdir(parents=True,exist_ok=True)
    path=folder/(record['id'].split(':',1)[1]+'.json')
    raw=canonical(dict(id=record['id'],job=job,reason=request.get('reason'),phase_id=request.get('phase_id')))+b'\n'
    if not path.is_file() or path.read_bytes()!=raw:
        fd,tmp=tempfile.mkstemp(prefix='.code-',dir=folder)
        try:
            with os.fdopen(fd,'wb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            os.replace(tmp,path)
            from .library_closeout import sync_directory
            sync_directory(folder)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return record

def _source_code(root,source_id,route):
    if root is None or not source_id:return []
    folder=Path(root)/'code-index'/digest(str(source_id).encode())[:24]
    out=[]
    if not folder.is_dir():return out
    for path in sorted(folder.glob('*.json')):
        try:row=json.loads(path.read_bytes())
        except (OSError,ValueError,KeyError,TypeError):continue
        name=row.get('id','')
        if name!='task-code:'+path.stem or not (Path(root)/'codes'/path.name).is_file():continue
        from .library_closeout import method_visible
        if not method_visible(Path(root),name):continue
        call=dict(tool='read_prelude_skill',arguments=dict(path=name.replace(':','/',1))) if route=='prelude' else dict(tool='read_operation_method',arguments=dict(name=name))
        out.append(dict(row,open=call,code_files=[name]))
    return out

def _read_record(path, kind, *, _staging=False):
    if kind=='code' and not _staging:
        from .library_closeout import method_visible
        if not method_visible(path.parent.parent,'task-code:'+path.stem):raise ValueError('Code publication is incomplete.')
    raw=path.read_bytes();v=json.loads(raw)
    name='task-'+kind+':'+path.stem
    if v.get('schema')!=SCHEMA or v.get('kind')!=kind or v.get('id')!=name:
        raise ValueError('Task experience record identity differs')
    body={k:x for k,x in v.items() if k!='id'}
    if digest(canonical(body))[:24]!=path.stem:raise ValueError('Task experience record content differs')
    return v

@lru_cache(maxsize=4)
def _cached_catalog(root, stamp):
    data={}
    for kind in ('case','guide'):
        folder=root/(kind+'s')
        if not folder.is_dir():continue
        for p in sorted(folder.glob('*.json')):
            try:
                row=_read_record(p,kind);data[row['id']]=row
            except (OSError,ValueError,KeyError,TypeError):continue
    from .library_policy import visible
    return visible(data,root)

def catalog(root=None):
    root=Path(root) if root is not None else root_path()
    if root is None:return {}
    from .library_catalog import bulk
    packed=bulk(root,0)
    if packed is not None:return packed
    stamp=tuple((root/p).stat().st_mtime_ns if (root/p).is_dir() else None for p in ('cases','guides','.owners'))
    return dict(_cached_catalog(root,stamp))

def publish_guide(root, guide, *, current_case=None, known_methods=(), origin=None):
    """A guide is an explicit Agent synthesis, not an automatic ranking or a new solve."""
    all_rows=catalog(root);g=dict(guide,tags=normalize_tags(guide.get('tags',[])))
    # This legacy guide can refer to its own case before their single publication.
    if current_case and current_case not in all_rows and 'current' in g['case_ids'] and origin and origin.get('author')=='original_stage_owner' and not origin.get('family_tx'):
        from .library_catalog import _retained, ROLE
        staged=_retained(root,{'id':current_case},'case')
        if staged['origin']!=origin or origin.get('stage')!=ROLE:
            raise ValueError('Use this owner’s exact case for current.')
        all_rows[current_case]=staged
        known_methods=set(known_methods)|{x['name'] for x in staged['skills']}
    refs=list(dict.fromkeys(current_case if x=='current' else x for x in g['case_ids']))
    if not refs or any(r not in all_rows or all_rows[r]['kind']!='case' for r in refs):raise ValueError('Use the exact case IDs from task-find or current')
    g['case_ids']=refs
    predecessor=list(dict.fromkeys(g.get('supersedes',[])))
    if any(r not in all_rows or all_rows[r]['kind']!='guide' for r in predecessor):raise ValueError('Supersedes must name retained guides')
    g['supersedes']=predecessor
    known=set(known_methods)
    methods=g.get('preferred_methods',[])
    deprecated=g.get('retired_for_this_family',[])
    if any(x not in known for x in methods) or any(x['method'] not in known for x in deprecated):
        raise ValueError('Use exact existing workbench method IDs; retired-for-family is not deletion')
    if set(methods)&{x['method'] for x in deprecated}:raise ValueError('A guide cannot prefer and retire the same method')
    return _write(root,'guide',dict(guide=g,origin=origin or {}))

def words(text):
    return set(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',str(text).casefold()))-STOP

def matches(query, value):
    terms=words(value);result=[]
    for w in query:
        if any(w==t or (min(len(w),len(t))>=4 and (w==t+'s' or t==w+'s' or w==t+'ed' or t==w+'ed' or w==t+'ing' or t==w+'ing'))
               or ('\u3400'<=w[0]<='\u9fff' and (w in t or t in w)) for t in terms):
            result.append(w)
    return sorted(result)

def _task(row):return row['task'] if row['kind']=='case' else row['guide']
def _tagstring(tag):return ' '.join([tag['value'],*tag.get('aliases',[])])

def card(row, *, route='operation'):
    t=_task(row);name=row['id']
    if route=='prelude':
        go=dict(tool='read_prelude_skill',arguments=dict(path=name.replace(':','/',1)))
    else:go=dict(tool='read_operation_method',arguments=dict(name=name))
    result=dict(id=name,kind=row['kind'],title=t['title'],tags=t['tags'],
        takeaway=t.get('takeaway',t.get('what_changed',''))[:260],
        first_action=(t.get('fast_path') or [''])[0][:320],open=go)
    if row['kind']=='case':
        result.update(stage=row['origin'].get('stage'),source_id=row['origin'].get('source_id'),
                      skills=[v['name'] if isinstance(v,dict) else v for v in row['skills']])
    else:
        result.update(case_count=len(t['case_ids']),preferred_methods=t.get('preferred_methods',[]),
                      retired_for_this_family=t.get('retired_for_this_family',[]))
    from .library_policy import decorate
    return decorate(result,row)

def source_identity(value):
    if not isinstance(value,str) or not value:return None
    match=re.search(r'__([0-9a-f]{20})__',value)
    return match.group(1) if match else value

@lru_cache(maxsize=4096)
def _forms(word):
    """Small morphology expansion, not a fixed task taxonomy."""
    forms={word}
    if len(word)>=5:
        for ending in ('ing','ed','es','s'):
            if word.endswith(ending) and len(word)-len(ending)>=3:
                stem=word[:-len(ending)];forms.update((stem,stem+'e'))
    return frozenset(forms)

def _overlap(q, text):
    if not q or not text:return set()
    candidates=words(text)
    forms={v for x in candidates for v in _forms(x)}
    return {w for w in q if _forms(w)&forms or
            ('\u3400'<=w[0]<='\u9fff' and any(w in x or x in w for x in candidates if '\u3400'<=x[0]<='\u9fff'))}

def _label_fields(t):
    semantic=('task','operation','semantic','任务','动作','operation-element','task-type')
    object_fields=('object','物体','物品','object-name','object-type','functional-counterpart','primary-object','secondary-object','counterpart')
    labels=' '.join(_tagstring(x) for x in t['tags'] if x['facet'].casefold() in semantic)
    objs=' '.join(_tagstring(x) for x in t['tags'] if x['facet'].casefold() in object_fields)
    physics=' '.join(_tagstring(x) for x in t['tags'] if x['facet'].casefold() not in semantic+object_fields+('record-status','source-phase'))
    title=t['title'].removeprefix('Original owner record: ')
    phrases=' '.join([title,*t.get('search_aliases',[])])
    return labels,objs,physics,phrases


def _case_object_language(result,data,fields,route):
    """A named object can find a relevant owner account, never authorize its code."""
    from .library_index import _kin_phrase,record_allowed,pol,lang
    query=result.get('query','')
    if ':'in query or os.getenv('DEX_RUA_KINEMATIC_LIBRARY')!='strong':return
    text=_kin_phrase(re.sub(r'\b(not|never|without) (?:use|using|include|including|look for)\s+|(?:不要|别|无需|不用|不想|不需要|不)(?:找|看|用|查|检查)(?=[\u3400-\u9fff])',' not ',query,flags=re.I))
    pos=set(lang.concepts(text));neg=set(lang.concepts(text,negative=True))
    # A length unit, numeric multiplier or instruction to rescale is not a weighing device.
    numeric=re.search(r'\b(?:normali[sz]e|geometric|geometry|coordinate|mesh|image|video|rgb|numeric|model|spatial|rotation|render|zoom|motion|axis)[ _-]+scale\b'
        r'|\bscale\s+(?:the|this|these|those|a|an|my|your|our|all|target|source|mesh(?:es)?|qpos|qvel|vectors?|values?|sizes?|dimensions?|weights?|'
        r'normals?|plots?|transforms?|grids?|distances?|joint|poses?|units?|trajector(?:y|ies)|translations?|corrections?|steps?|offsets?|velocities|coordinates?|by|to)\b',text,re.I)
    if numeric or re.search(r'\bscal(?:es?|ed|ing)\b',text,re.I) and ('object-name','scale')not in pos:neg.add(('object-name','scale'))
    excluded={k for k in neg if k[0]=='object-name'}
    wanted={k for k in pos-neg if k[0]=='object-name'}
    if not (wanted or excluded):return
    _,terms,ranks=pol._fast_tags(data)
    blocked=set()
    if excluded:
        blocked=set.union(*(terms.get(k,set())for k in excluded))
        bad=set(pol._tags(excluded))
        for key in ('similar_cases','analogical_cases','archive_cases','active_guides','analogical_guides'):
            for row in result.get(key,[]):
                ident=row.get('id')
                if ident in fields and excluded.intersection(lang.concepts(fields[ident][1])):blocked.add(ident)
        for section in ('similar_cases','analogical_cases','archive_cases','active_guides','analogical_guides'):
            result[section]=[r for r in result.get(section,[])if r.get('id')not in blocked and not(numeric and not wanted)]
        for section in ('related','methods','related_methods'):
            if section in result:result[section]=[c for c in result[section] if not bad.intersection(c.get('matched_tags',()))]
        for section in ('matched_tags','query_tags'):
            if section in result:result[section]=[t for t in result[section]if t not in bad]
    if not wanted or neg-excluded or any(result.get(k)for k in ('methods','similar_cases','analogical_cases','active_guides','analogical_guides','archive_cases')):return
    if any(k not in ('object-name','object-type')and not(k=='work-kind'and v in ('inspect','read','search','index','observe')) for k,v in pos):return
    # The scene inventory alone is not a role label. Check only the small
    # matching postings, and only the author's structured object fields.
    ids=set.intersection(*(terms.get(k,set())for k in wanted))
    valid=[i for i in ids-blocked if i in fields and ranks[i]<=3 and data[i]['kind']=='case'
           and record_allowed(data[i]['origin']) and wanted<=set(lang.concepts(fields[i][1]))
           and not excluded.intersection(lang.concepts(fields[i][1]))]
    if not valid:return
    def order(i):
        obj=' '.join(t['value']for t in _task(data[i])['tags']if t['facet']=='primary-object')
        return (ranks[i],not wanted.intersection(lang.concepts(obj)),i)
    out=[]
    for key in pol.diverse(data,sorted(valid,key=order))[:3]:
        hit=card(data[key],route=route)
        out.append(dict(title=hit['title'],open=hit['open'],matched_tags=pol._tags(wanted),
                   missing_tags=pol._tags(pos-wanted-neg),use='Original case names this object. Check its role and phase. No direct method is implied.'))
    if out:result['related']=out

def _state_words(text):
    # A starting state is not a requested transition.
    text=re.sub(r'\b(?:the|a|an|its|their|rotate|from|into|on|already|moving|partly)\s+(?:open|closed|opened)\s+(?=[a-z])',' ',text)
    text=re.sub(r'\bclosed\s+(?=laptop|microwave)','',text)
    text=re.sub(r'\bopen\s+(?=laptop\s+(?:usb|port|socket|connector)\b)','',text)
    return re.sub(r'(?:打开|开启|翻开|合上|关上|闭合|关闭)(?=的(?:笔记本|电脑|屏幕|盖板|盖子|门|微波炉|\s*laptop))','',text)


def _affirmed(text):
    text=re.sub(r'\bclosure\b','closing',text)
    return re.sub(r"\b(?:not|never|without|avoid|rather than|instead of|don['’]t)\s+(?:open(?:ing)?|clos(?:e|ing)|shut)\b|(?:不要|不必|不需要|无需|避免|并非|不是|而非|别)\s*(?:打开|开启|翻开|关闭|关上|合上|闭合)",' ',_state_words(text))


def _task_phrase(query):
    """Extend task lookup only for a named hinged assembly. Leave owner tags unchanged."""
    from . import library_language as lang
    text=str(query).casefold().replace('_',' ')
    if not re.search(r'\b(?:open(?:ed|ing|s)?|clos(?:e[ds]?|ing|ure)|shut)\b|合上|关闭|关上|闭合|合盖|闭盖|翻开|打开|开启|开盖|掀开',text):
        return query,set(),set(),set()
    if re.search(r'laptop|笔记本|notebook[ -]+(?:computer|screen|display)',text) and not re.search(r'纸质|笔记本纸|纸页|书页|翻页|记事本|活页|\b(?:paper|bound|pages?)\b',text):
        text=re.sub(r'笔记本(?!电脑|屏幕|底座|盖板)|\bnotebook[ -]+(?:screen|display)\b',' laptop ',text)
        text=re.sub(r'合盖|闭盖|\bclosure\b',' close ',text)
        text=re.sub('开盖|掀开',' open ',text)
        text=re.sub(r'(?<=笔记本电脑)的?盖子','',text)
    text=re.sub(r"\b(?:rather than|instead of|don['’]t)\s+|而非|不必",' not ',_state_words(text))
    text=re.sub(r'\bclose(?=\s+to\b)','near',text)
    text=re.sub(r'\b(opens|closes)\b',lambda m:m[0][:-1],text)
    text=re.sub(r'\bnot the\s+','not ',text)
    terms=lang.concepts(text);negative=lang.concepts(text,negative=True)
    def assemblies(tags):
        names={v for k,v in tags if k=='object-name'}
        return {p for p,children in lang.ASSEMBLIES.items() if names&{p,*children} and any(v.endswith(('-lid','-door')) for v in children)}
    names=assemblies(terms);excluded=assemblies(negative)
    if not names and not excluded:return query,set(),set(),set()
    wanted={v for k,v in terms if k=='operation-element' and v in ('open','close')}
    # Opening a file on a laptop or using its already open side port is
    # not a task to move its lid. Negative-only queries imply no opposite.
    if not wanted:return text,set(),set(),names|excluded
    return text,wanted,names-excluded,excluded


def search(query, *, root=None, limit=4, route='operation', context='', _explicit=False):
    from collections import Counter
    import math
    data=catalog(root)
    if _explicit:
        from .library_index import named_method
        named=named_method(data,query,root,route)
        if named:return named
    lookup,require,assemblies,blocked=_task_phrase(query)
    q=words(query)|require|assemblies;secondary=words(context)-q
    # Remove evidence bureaucracy, not task vocabulary, from a source query.
    noise=set('observed inferred authority frames basis statement source video visible requested original current prior final actual scene operation evidence left right same result task motion successful record owner'.split())
    q-=noise; secondary-=noise
    superseded={x for v in data.values() if v['kind']=='guide' for x in v['guide'].get('supersedes',[])}
    superseded.update(v['origin'].get('supersedes_case') for v in data.values() if v['kind']=='case' and v['origin'].get('supersedes_case'))
    superseded.update(k for k,v in data.items()if v.get('origin',{}).get('archive_only'))
    fields={ident:_label_fields(_task(row)) for ident,row in data.items() if ident not in superseded}
    df=Counter()
    for labels,objs,physics,title in fields.values():
        df.update(set(w for x in words(labels+' '+objs+' '+title) for w in _forms(x)))
    def weight(w):return math.log1p(len(fields)/(1+min((df[x] for x in _forms(w) if df[x]),default=1)))
    def val(ws):return sum(weight(w) for w in ws)
    generic=words(GENERIC_ACTIONS+' take set bring go keep make work use grasp grip support check transfer stable change start end down up next')
    generic_forms={x for v in generic for x in _forms(v)}
    generic_parts=words('lid cap cover knob rim handle base mat deck surface panel side part piece frame end housing support block top bottom receiving region terminal contact')
    part_forms={x for v in generic_parts for x in _forms(v)}
    # Direction terms differentiate opposite functional transitions of the same pair.
    # A multi-action task may legitimately mention both; no fixed task classes.
    def directions(value):
        words_=words(value)
        txt=str(value).casefold()
        groups={'mate':('insert inserts inserted inserting insertion seat seated seating connect connects connecting mating','插入 插接 接入'),
                'separate':('extract extracts extracted extracting extraction disconnect disconnects disconnecting detach detached detaching unplug unplugs unplugging removal remove removes removed removing withdraw withdraws withdrawing uncap uncaps uncapping uncover uncovers','拔出 分离 揭盖 取出'),
                'open':('open opens opening opened uncap uncaps uncover uncovers','打开 揭盖'),
                'close':('close closes closed closing shut shuts recap recaps','关闭 合上 盖回')}
        return {k for k,(eng,cn) in groups.items() if words_.intersection(eng.split()) or any(x in txt for x in cn.split())}
    query_dirs=directions(query)
    if require or blocked:
        query_dirs=(query_dirs-{'open','close'})|require
        if re.search(r'\b(?:usb|plug|connector)[ -]+withdrawal\b',lookup):query_dirs.add('separate')
    # Distinct semantic task verbs should not turn shared object identity into
    # a direct solution for another function (weighing a ring vs stacking it).
    functional_verbs=('weigh tare measure-weight','stack stacking','pour pouring decant','cut slice chop','shake stirring stir','fold folding')
    selected_verbs=[v for v in functional_verbs if _overlap(q,v)]
    def distinctive(ws):return {w for w in ws if not (_forms(w)&generic_forms)}
    semantic=[];archive=[];analogical=[];guides=[];analogical_guides=[]
    # Per query. Never retain credentials, method bindings, titles or search results.
    @lru_cache(maxsize=1024)
    def score_words(text):
        candidates=words(text)
        return ({v for x in candidates for v in _forms(x)},tuple(x for x in candidates if '\u3400'<=x[0]<='\u9fff'))
    def matcher(terms):
        pairs=tuple((w,_forms(w)) for w in terms)
        han={w for w in terms if '\u3400'<=w[0]<='\u9fff'}
        def hits(text):
            if not pairs or not text:return set()
            forms,strings=score_words(text)
            return {w for w,variants in pairs if not variants.isdisjoint(forms) or
                    (w in han and any(w in x or x in w for x in strings))}
        return hits
    direct_hits=matcher(q)
    all_hits=matcher(q|secondary)
    extra_hits=matcher(secondary)
    norm_query=' '.join(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',str(query).casefold()))
    original_title=False
    canonical=next(iter(require))+' '+next(iter(assemblies)) if len(require)==len(assemblies)==1 else ''
    for ident,(labels,objs,physics,title) in fields.items():
        own_title=bool(require or blocked) and _task(data[ident])['title'].removeprefix('Original owner record: ').casefold()==query.casefold()
        if own_title:original_title=True
        row=data[ident];t=_task(row)
        label_hits=direct_hits(labels);object_hits=direct_hits(objs);text_hits=direct_hits(title)
        physical_hits=all_hits(physics)
        context_hits=extra_hits(labels+' '+objs+' '+title)
        label_anchor=distinctive(label_hits);object_anchor=distinctive(object_hits);text_anchor=distinctive(text_hits)
        object_core={w for w in object_anchor if not (_forms(w)&part_forms)}
        title_actions=labels+' '+title
        row_dirs=directions(_affirmed(title_actions.casefold()) if require or blocked else title_actions)
        contradictions=any((a in query_dirs and b not in query_dirs and b in row_dirs and a not in row_dirs)
                           or (b in query_dirs and a not in query_dirs and a in row_dirs and b not in row_dirs)
                           for a,b in (('mate','separate'),('open','close')))
        # A generic verb or a common physical word alone cannot define a task family.
        # Require actual salient semantic evidence from the primary task text.
        direct=(bool(object_anchor and (label_hits or len(text_anchor)>=2))
                or bool(len(label_anchor)>=2)
                or bool(label_anchor and (label_hits-label_anchor) and text_anchor)
                or bool(len(text_anchor)>=2 and (label_hits or len(text_hits-text_anchor)>=1))
                or bool(not q and t.get('fast_path')))
        if q and not (label_hits or object_hits or text_hits or physical_hits):continue
        score=(5*val(object_anchor)+4*val(label_anchor)+2*val(label_hits-label_anchor)
               +3*val(text_anchor)+.7*val(text_hits-text_anchor)+.45*val(context_hits))
        # Whole authored task phrase is stronger than generic prose overlap.
        task_alias=[t['title'].removeprefix('Original owner record: '),*t.get('search_aliases',[]),*[x['value'] for x in t['tags'] if x['facet'].casefold() in ('task','operation','semantic','任务','动作')]]
        for value in task_alias:
            phrase=' '.join(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',value.casefold()))
            if phrase and len(words(phrase))>=2 and (phrase in norm_query or (norm_query in phrase and len(q)>=2)):
                score+=8;direct=True;break
        # A structured object label is authoritative for task-family matching.
        # Common part terms (lid, cap, handle) alone are an analogy, not the same task.
        if canonical and not objs and canonical in title.casefold():direct=True
        if objs and not object_core:direct=False
        if contradictions:direct=False;score-=4
        if direct and (require or blocked) and not own_title:
            entities=words(objs+' '+title)
            if blocked&entities and row_dirs&{'open','close'}:direct=False
            if require and not ((require&row_dirs and assemblies&entities) or (query_dirs-require)&row_dirs):direct=False
        if selected_verbs and not any(_overlap(words(labels+' '+title),v) for v in selected_verbs):
            direct=False
        c=card(row,route=route)
        c['matched']=dict(task_terms=sorted(text_hits),task_label_terms=sorted(label_hits),object_terms=sorted(object_hits),physical_terms=sorted(physical_hits),context_terms=sorted(context_hits))
        if row['kind']=='guide':
            (guides if direct else analogical_guides).append((score if direct else val(physical_hits)+.25*score,ident,c))
        else:
            owned_walkthrough=bool(t.get('fast_path')) and bool(t.get('breakthroughs')) and not t['title'].startswith('Original owner record:')
            c['actionable_experience']=owned_walkthrough or bool([v for v in row.get('skills',[]) if isinstance(v,dict) and v.get('code')])
            if (t['title'].startswith('Original owner record:') or
                row['origin'].get('evidence_grade') in ('low_quality_counterexample','counterexample','original_functional_closeout_with_quality_residuals_not_exemplar')):
                c['actionable_experience']=False
            if direct and c['actionable_experience']:semantic.append((score,ident,c))
            elif direct:archive.append((score,ident,c))
            elif physical_hits or text_anchor or object_anchor:analogical.append((val(physical_hits)+.25*score,ident,c))
    def top(rows):
        from .library_index import collapse
        return collapse(data,sorted(rows,key=lambda z:(-z[0],z[1])),limit,route)
    # Distinguish useful previous solution from source-signoff archives. Do not
    # fill a direct shelf with unrelated guesses when there is no actual match.
    def relevant_analog(rows):
        return top([z for z in rows if z[0]>0 and (z[2]['matched']['physical_terms'] or len(z[2]['matched']['object_terms'])>=1 or len(z[2]['matched']['task_terms'])>=2)])
    from .library_policy import by_language
    from .library_index import suggest
    if original_title:lookup=query
    recommendations=suggest(lookup,data,root,route,by_language(lookup,data,card,route,root))
    if blocked and not require and not original_title and 'methods' in recommendations:
        # An object alone cannot turn a negation or a file action into an instruction to move the lid.
        recommendations['methods']=[m for m in recommendations['methods']
            if not any(m.get('matched_tags')==['object-name:'+name] for name in blocked)]
    if _explicit:
        from .library_index import related_title
        related_title(recommendations,query,data,root,route)
    result=dict(query=query,**recommendations,active_guides=top(guides),analogical_guides=relevant_analog(analogical_guides),
                similar_cases=top(semantic),archive_cases=top(archive),analogical_cases=relevant_analog(analogical),
                note='Direct task evidence uses the authored task statement and salient object/action labels. Raw signed archives are separate. Analogy is not a direct match; choose and adapt, never copy control coordinates.')
    if _explicit:_case_object_language(result,data,fields,route)
    from .library_index import arrange
    return arrange(result,data,root,route)

def family_preferences(query, root=None):
    # Only follow explicit scoped choices in directly matched active guides.
    # Exact method IDs and historical guides are not removed.
    direct=search(query,root=root)['active_guides']
    preferred=list(dict.fromkeys(m for g in direct for m in g.get('preferred_methods',[])))
    retired={r['method']:r['reason'] for g in direct for r in g.get('retired_for_this_family',[]) if r['method'] not in preferred}
    return dict(guides=[g['id'] for g in direct],preferred=preferred,retired_for_this_family=retired)

def tag_catalog(root=None):
    counts={}
    for row in catalog(root).values():
        for tag in _task(row)['tags']:
            k=(tag['facet'],tag['value']);counts[k]=counts.get(k,0)+1
    return dict(tags=[dict(facet=k[0],value=k[1],records=n) for k,n in sorted(counts.items())])

def _kinematic_query(result,root,route):
    """Map narrow physical questions to verified entry points, preserving exclusions."""
    from .library_index import view, eligible, _kin_phrase
    from .library_language import concepts
    from .library_policy import excludes
    q=result.get('query') or ''
    if (result.get('matched_method_title') or result.get('matched_method_alias') or ':'in q
            or route!='operation' or os.getenv('DEX_RUA_KINEMATIC_LIBRARY')!='strong'):return result
    t=_kin_phrase(q).lower()
    wanted=set(concepts(t))
    negative=set(concepts(t,negative=True))
    # A geometric witness has no force channel.
    if (('subject','contact-load')in wanted or re.search(r'接触力|力矩|承重|受力|载荷|\b(?:contact force|torque|wrench|normal force|bearing load)s?\b',t)) and (
            ('subject','contact-load')not in negative and not re.search(r'(?:不[看要]|无需|without|no )\s*(?:contact |normal )?(?:force|接触力|载荷)',t)):
        result['methods']=[]
        for item in result.get('related_methods',()):
            item['use']='Geometric analogy only. The guide does not establish forces or loads.'
        result['note']='A geometric contact or crossing cannot establish physical load.'
        return result
    if any(k in ('object-name','object-type','grasp','hand-coordination') for k,v in wanted):return result
    if not re.search(r'\b(?:hand|wrist|finger|thumb|joint|palm)\w*\b|腕|手|指|掌|关节',t):return result
    if re.search(r'\b(?:not|no|without|exclude|ignore)\b|不要|不查|无需|忽略|排除',t):
        if negative!={('operation-element','handoff')}:return result
    inspecting=re.search(r'\b(?:inspect|check|measure|read)\b|测量|检查|核实|核对|查看',t)
    editing=re.search(r'\b(?:repair|fix|modify|adjust|correct|export|save|write|build|construct|smooth)\w*\b|修正|修复|修改|调整|导出|写回|构造|平滑',t)
    jump=re.search(r'跳变|突跳|抖动|\b(?:jumps?|jitter)\b',t)
    if editing:
        if jump and re.search(r'保持握持|不要松手|\b(?:maintain|keep|preserve) (?:the )?grip\b',t) and not re.search(
                r'\b(?:free|after|release)\b|自由指|松开后|释放后|撤手后',t):
            choices=('smooth_held',)
        else:return result
    elif inspecting and jump:
        choices=('measure_between_knots',)
    elif re.search(r'碰撞对|碰撞配对|\bcollision pairs?\b',t):
        choices=('collision_enabled_pairs','physical_hand_geometries','contact_capable_geometries')
    elif inspecting and re.search(r'穿模|穿透|自碰|碰撞|\b(?:hand overlap|hand penetration|self collision)\b',t) and not re.search(
            r'\b(?:then|after|before|compare|versus|verify|all|whole)\b|同时|然后|对比',t):
        if re.search(r'帧间|插值|中点|\b(?:between|midpoints?|interpolat\w*)\b',t):
            choices=('measure_between_knots',)
        else:choices=('clearance',)
    elif re.search(r'\bjacobian\w*|雅可比',t) and re.search(r'材料|物质|手|指|腕|掌|hand|finger|material|wrist|palm',t) and not (
            wanted & {('subject','collision'),('subject','contact')}):
        choices=('material_jacobian','select_surface')
    elif re.search(r'(?:关节|腕指|手指|手腕).{0,10}(?:编号|索引|映射|布局|清单|列表)|\b(?:hand|joint|finger|wrist)[ -](?:joint )?(?:layout|indices|ids|index|mapping|list|names)\b',t):
        choices=('hands','inventory')
    elif re.search(r'手型|指节几何|手部清单|\b(?:hand inventory|hand model|finger geometr(?:y|ies))\b',t):
        choices=('inventory','select_surface')
    else:return result
    idx=view(catalog(root),root)
    names={}
    for i in idx.by_tag.get(('subject','reference'),()):
        m=idx.items[i]
        if m.get('engineering_qualified') and m.get('scope')=='general' and eligible(m):
            for f in m.get('functions',()):
                if f in choices:names[f]=i
    for n in choices:
        for module in ('retarget.robot_binding','retarget.kinematic','retarget.hand_model'):
            i=idx.by_name.get('agent_retarget.'+module+'.'+n)
            if i is not None and idx.items[i]['kind']=='python':names[n]=i
    for i in idx.by_tag.get(('subject','clearance'),()):
        if idx.items[i]['key']=='installed:kinematic-workbench#clearance':names['clearance']=i
    blocked=excludes(wanted,negative)
    found=[names[k] for k in choices if k in names and names[k] not in idx.previous and not idx.method_tags[names[k]]&blocked]
    cards=[m for m in idx.render(found,route,wanted,max_count=3,ranked=True) if m.get('kind')!='unavailable']
    if cards:result['methods']=cards
    return result

def _kin_find_brief(result):
    """The full task and alias lists stay on each exact ID and task-tag page."""
    for field in ('similar_cases','active_guides','archive_cases','analogical_cases','analogical_guides'):
        items=[]
        for hit in result.get(field,()):
            row=dict(hit)
            if field in ('analogical_guides','analogical_cases','archive_cases'):
                # Keep the analogy, its physical advice, and the exact address.
                # Its full tags and code are not current-task invocation fields.
                for field_name in ('tags','retained_code','skills','preferred_methods','reuse_entry'):
                    row.pop(field_name,None)
            if row.get('tags'):
                row['tags']=[dict(facet=v['facet'],value=v['value'])for v in row['tags']]
            if row.get('group')==(row.get('task_group') or {}).get('group'):row.pop('group',None)
            items.append(row)
        if items:result[field]=items
    return result

def read(name, *, root=None, route='operation', start=1):
    from .library_language import lookup_name
    name=lookup_name(name)
    from .library_index import check_home
    if root is not None:check_home(Path(root))
    from .library_jobs import describe_code
    from .library_policy import tag_lookup
    if name=='task-tags' or name.startswith(('task-tags:','task-tag:')):
        return tag_lookup(catalog(root),name,card,route,start=start,root=root)
    if name.startswith('task-code:'):
        key=name.removeprefix('task-code:')
        if not re.fullmatch(r'[0-9a-f]{24}',key):raise ValueError('Choose an exact task-code ID')
        home=Path(root) if root is not None else root_path()
        if home is None:raise ValueError('Task experience library unavailable')
        try:return describe_code(dict(record=_read_record(home/'codes'/(key+'.json'),'code')),root)
        except (OSError,ValueError) as error:raise ValueError('Historical code record unavailable: '+str(error)) from error
    if name.startswith('task-find:'):
        from .library_index import narrow_lookup
        result=narrow_lookup(search(name.removeprefix('task-find:').strip(),root=root,route=route,_explicit=True))
        if os.getenv('DEX_RUA_KINEMATIC_LIBRARY')=='strong' and route=='operation':
            return _kin_find_brief(_kinematic_query(result,root,route))
        return result
    if name.startswith(('task-case:','task-guide:')):
        data=catalog(root);row=data.get(name)
        if row is None:raise ValueError('Choose an exact task record ID from the task catalog')
        superseded={x for r in data.values() if r['kind']=='guide' for x in r['guide'].get('supersedes',[])}
        result=dict(record=row.get('_retained_record',row))
        if '_retained_record' in row and not row['guide']['case_ids']:
            result['status']='historical_exact_guide'
        if row['origin'].get('reuse_entry'):result['reuse_entry']=row['origin']['reuse_entry']
        if row['kind']=='guide':
            if name in superseded:result['status']='historical_exact_guide'
            result['method_calls']=[dict(tool='read_operation_method',arguments={'name':m}) for m in row['guide'].get('preferred_methods',[])]
        else:
            # No model inference: these are explicit links authored in a current guide.
            result['related_active_guides']=[card(r,route=route) for k,r in data.items() if r['kind']=='guide' and k not in superseded and name in r['guide']['case_ids']][:4]
            # A new owner closeout can bind exact preserved source-code IDs even when source_id was unavailable.
            if row['origin'].get('task_code_ids'):
                result['historical_code_ids']=row['origin']['task_code_ids']
        from .library_index import view, linked_code, record_allowed, eligible, projection
        index=view(data,root)
        result=index.enrich(result,name,route)
        # Keep the immutable author record intact. A source UID can be shared
        # by unrelated attempts. Use the same owner links and eligibility as
        # the current shelf, including old records without explicit code IDs.
        current=name not in index.gone and record_allowed(row['origin'])
        if entry:=result.get('reuse_entry'):
            ref=entry.get('arguments',{}).get('name')
            if not current or not (candidate:=projection(root).get(ref)) or not eligible(candidate):
                result.pop('reuse_entry')
        if row['kind']=='case':
            home=Path(root) if root is not None else root_path()
            source=row['origin'].get('source_id') or row['origin'].get('owner_session')
            shown=[m['name'] for m in result.get('methods',()) if m.get('name')]
            result['historical_code']=linked_code(dict(id=name,preferred_methods=shown),root,route,
                lambda:_source_code(home,source,route)) if current else []
        return result
    raise ValueError('Choose task-find:<question>, task-tag:<facet>:<value>, task-tags or an exact task record')

def _statement(value):
    if isinstance(value,dict):
        return str(value.get('statement') or value.get('activity') or value.get('title') or '')
    return str(value or '')

def _method_card(name, workbench=None, inputs=None):
    out=dict(name=name,open=dict(tool='read_operation_method',arguments=dict(name=name)))
    if workbench is None:return out
    try:
        from .workbench_learning import read_project_skill
        from .library_index import project_page
        row=read_project_skill(name,1)
        _,invocation=project_page(row,getattr(workbench,'named_inputs',workbench.inputs)() if inputs is None else inputs)
        if invocation:out['invocation']=invocation
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):pass
    return out

def initial_shelf(context, route='operation', root=None, workbench=None, *, _results=None, _inputs=None):
    op=context.get('source_operation') or context.get('source') or {}
    if not isinstance(op,dict):op={'activity':str(op)}
    source=context.get('source_task') or context.get('task_card') or {}
    # The primary query is the author's actual task statement, not str(dict)
    # with "frames", "authority", or a generic protocol prompt.
    query=next((x for x in (_statement(op.get('activity')),_statement(source),_statement(context.get('task')),_statement(context.get('prompt'))) if x),'')
    extra=' '.join(x for x in (_statement(op.get('object_objective')),_statement(op.get('operation_narrative'))) if x)
    results=_results if _results is not None else search(query,root=root,limit=2,route=route,context=extra) if query else {}
    from .library_index import initial_experience
    results=initial_experience(context,results,route,root,workbench)
    if route=='prelude':
        lookup=dict(tool='search_prelude_skills',arguments={'query':'<task or physical analogy>'})
    else:
        lookup=dict(tool='read_operation_method',arguments={'name':'task-find:<task or physical analogy>'})
    home=Path(root) if root is not None else root_path()
    try:inputs=_inputs if _inputs is not None else (getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else None)
    except (OSError,ValueError,KeyError,TypeError):inputs={}
    exposed_methods=set()
    from .library_index import linked_code,KIN
    brief=(KIN and route=='operation' and os.getenv('DEX_RUA_KINEMATIC_LIBRARY')=='strong'
           and context.get('kinematic_input_mode','strong')=='strong' and context.get('input_mode','strong')=='strong')
    def short(items, executable=True):
        out=[]
        for x in items:
            row=dict(id=x['id'],title=x['title'],takeaway=x.get('takeaway'),first_action=x.get('first_action'),open=x['open'])
            if not executable:row['role']='Open on demand; not a direct executable recommendation'
            if x.get('task_group'):row['task_group']=x['task_group']
            names=x.get('preferred_methods') or x.get('skills') or []
            names=[n for n in names if isinstance(n,str) and n.startswith('workbench:')]
            if names and executable and route=='operation':
                cards=([dict(name=n,open=dict(tool="read_operation_method",arguments=dict(name=n))) for n in names[:3]]
                       if brief else [_method_card(n,workbench,inputs=inputs) for n in names[:3]])
                selected=next((c for c in cards if c.get('invocation') and not c['invocation'].get('missing_current_handles')),cards[0])
                row['preferred_method']=selected['name']
                if selected['name'] in exposed_methods:
                    row['method']={'name':selected['name'],'open':selected['open'],'invocation_already_shown':True}
                else:
                    row['method']=selected;exposed_methods.add(selected['name'])
                if len(cards)>1:row['alternative_methods']=[c['open'] for c in cards if c is not selected]
            if brief and executable and x.get('id'):
                source=catalog(root).get(x['id'])
                if source:
                    task=_task(source)
                    boundary=task.get('limits') or next(iter(task.get('avoid') or ()),None)
                    if isinstance(boundary,str) and boundary:
                        row['limit']=boundary if len(boundary)<=180 else boundary[:177].rsplit(' ',1)[0]+'…'
            if home and executable and x.get('source_id'):
                code=linked_code(x,root,route,lambda:_source_code(home,x['source_id'],route))
                if code:row['historical_code']=[{k:v[k] for k in ('id','title','name','summary','open','code_files') if k in v} for v in code[:2]]
            out.append(row)
        return out
    guides=short(results.get('active_guides',[])[:1])
    cases=short(results.get('similar_cases',[])[:2])
    analogic=not (guides or cases)
    if _results is not None:
        from .library_index import scoped_inputs
        scoped_inputs(_results,inputs=inputs or {},root=root)
    from .library_policy import intake,compact_shelf
    shelf=dict(query=query,lookup=lookup,similar_cases=cases,**intake(context,results,root,route,card,workbench,inputs=inputs),
        active_guides=guides,archive_cases=short(results.get('archive_cases',[])[:1],False),
        analogical_cases=short(results.get('analogical_cases',[])[:1],analogic),
        analogical_guides=short(results.get('analogical_guides',[])[:1],analogic),
        use='First inspect the directly matching actionable experience/Guide and available executable method; reuse or adapt its decisive control when appropriate. Archives are evidence, not a fast solution. For different tasks use the listed physical analogies; do not force an unrelated method. No extra required lookup or review.')
    shelf=compact_shelf(shelf)
    if brief and _results is None and (entry:=_kin_calls(context,inputs,root)):
        shelf['numerics']=entry
    return _kin_brief(shelf,_results) if brief else shelf

def _kin_calls(context,inputs,root):
    """Existing tested numerical methods, addressed through this Library generation only."""
    from .library_index import named_method
    from .library_policy import fill_current
    if context.get('task_experience') or context.get('stage') not in (None,'reference.kinematics'):return {}
    if not {'compiled_reference.npz','compiled_model.mjb'} <= set(inputs or ()):return {}
    out={}
    for key in ('measure_between_knots','repair_contacts','fit_contacts','smooth_held'):
        match=named_method(catalog(root),key,root,'operation')or{}
        if not match.get('matched_method_title'):continue
        hits=[m for m in match.get('methods',())if m.get('tool')=='run_case_skill' and
              m.get('scope')=='general' and m.get('kind')=='script' and
              key in m.get('functions',()) and (m.get('signature')or'').startswith(key+'(')]
        if len(hits)!=1:continue
        m=dict(hits[0])
        required=set(m.get('select',()))
        if ('request.candidate_id' not in required or required-{'request.candidate_id','request.parameters'}
                or set(m.get('request',{}))-{'candidate_id','parameters'}):continue
        fill_current(m,context,inputs)
        q=dict(m.get('request')or{})
        if 'candidate_id'not in q or 'request.candidate_id'in m['select']:continue
        if key in ('measure_between_knots','repair_contacts') and 'window_s'in m.get('parameters',{}):
            if (m.get('parameter_defaults')or{}).get('window_s',False) is None and 'parameters'not in q:
                q['parameters']={'window_s':None}
        out[key]=dict(name=m['name'],request=q)
    return out


def _kin_brief(shelf,results):
    """One invocation per applicable step. Full records stay addressable by immutable ID."""
    methods=shelf.get('methods') or []
    selected={m['name']:i for i,m in enumerate(methods)}
    for section in ('similar_cases','active_guides','analogical_cases','analogical_guides','archive_cases'):
        for row in shelf.get(section,()):
            if results is not None:
                for k in ('method','preferred_method','alternative_methods','historical_code','task_group','takeaway','first_action','role','limit'):
                    row.pop(k,None)
                continue
            if row.get('role'):
                for k in ('task_group','takeaway','first_action'):row.pop(k,None)
                continue
            step=row.get('method') or {}
            name=step.get('name')
            if name in selected:
                step.update(invocation_already_shown=True,method_index=selected[name])
            elif name:
                step['use']='Adapt geometry, hands and timing.'
            if row.get('historical_code'):
                row['historical_code']=[dict(id=m['id'])for m in row['historical_code']]
    for m in methods:
        if results is not None and any(x['name']==m['name'] and x.get('request')==m.get('request')
                for x in results.get('methods',())):
            for k in ('tags','parameters','parameter_defaults','match_basis','when','title','adapt',
                      'limit','source_match','functions','codes','skills','example','tested_model','based_on'):
                m.pop(k,None)
            continue
        if m.get('kind')!='script':continue
        # The open page carries unchanged original provenance, code and full labels.
        if m.get('matched_tags'):m.pop('tags',None)
        for k in ('functions','codes','skills','based_on','tested_model','applies_to'):
            m.pop(k,None)
        if m.get('adapt') and m['adapt'] in (m.get('limit') or ''):m.pop('adapt')
        if m.get('parameters') and m.get('parameter_defaults') is not None:
            if m.get('adapt','').startswith('request.parameters accepts replacements'):m.pop('adapt')
            parameters=m['parameters']
            if parameters.get('left') and parameters.get('right')==parameters['left']:
                m['parameters']=dict(parameters,right='Same options as left, chosen independently.')
    if results is not None:
        shelf.pop('lookup',None)
        shelf['use']='Current choices for the methods above. Consult their limits before transfer.'
    else:
        shelf['workbench_python']=(
            'import mujoco as mj\n'
            'from agent_retarget.retarget.robot_binding import hands, physical_hand_geometries\n'
            'from agent_retarget.retarget.hand_model import inventory, select_surface, material_jacobian\n'
            'from agent_retarget.retarget.kinematic import contact_capable_geometries, collision_enabled_pairs\n'
            'model = mj.MjModel.from_binary_path("/inputs/compiled_model.mjb")\n'
            'hand = hands(model)  # per side. Use model.jnt_qposadr for wrist_joints and finger_joints.\n'
            'surfaces = physical_hand_geometries(model, contact_capable_geometries(model))')
        shelf['numerical_lookup']='task-find:<function> for fit_contacts, repair_contacts, smooth_held or measure_between_knots.'
        if shelf.get('numerics'):
            shelf['numerical_lookup']=(
                'a=context["task_experience"]["numerics"][function]; q=dict(a["request"]). Check candidate_id, set <...> choices. '
                'For measure_between_knots set q["parameters"]={"window_s":[t0,t1]} in guide seconds. '
                'j=run_case_skill(name=a["name"],request=q,reason=purpose,wait_s=30). '
                'If completed and j["command_output"]["tail_offset_bytes"]==0 use json.loads(j["output_tail"]). For longer output use the job log. external_clearance.minima gives signed gap_mm per hand, object vs environment, knot vs midpoint. Check unresolved. '
                'sampled_contacts.peaks negative_mm=[left knot,midpoint,right knot], null means no measured overlap. Samples only. '
                'repair_contacts revises local overlap, smooth_held preserves grip and requires window_s, fit_contacts needs a chosen part and hand. '
                'task-find:<function> for options or editable code.')
        shelf['use']=('Choose an applicable method m. Edit request for the current hand, geometry and interval. '
            'run_case_skill(name=m["name"], request=m.get("request", {}), reason=purpose, wait_s=30). '
            'Use stage_arguments for a completed guide. Read or mount a historical_code id as an editable example.')
    return shelf


def phase_shelf(context, phase_id, workbench=None, root=None):
    op=context.get('source_operation') or context.get('source') or {}
    phase=next((x for x in op.get('phases',[]) if x.get('id')==phase_id),None)
    if not phase:return {}
    goal=phase.get('object_goal') or {}
    query=' '.join(x for x in (phase_id,phase['label'],_statement(goal.get('change'))) if x)
    # Preserve the owner's explicit selection and role scope on a node change.
    # Never infer a new selection from a camera, a trial or a parent seed.
    selected={k:context[k] for k in ('input_mode','kinematic_input_mode','stage','embodiment','current') if k in context}
    shelf=initial_shelf(dict(task=query,source_id=context.get('source_id'),task_experience=context.get('task_experience',{}),**selected),root=root,workbench=workbench)
    if not shelf.get('methods') and not any(shelf.get(k) for k in ('similar_cases','active_guides','analogical_cases','analogical_guides')):return {}
    return dict(query=query,similar_cases=shelf['similar_cases'][:1],active_guides=shelf['active_guides'][:1],
                **({'methods':shelf['methods']} if shelf.get('methods')else {}),lookup=shelf['lookup'],use='Relevant to this source node only; reuse or adapt on current parent. Other phases keep their own goals.')

def schema():
    text=dict(type='string',minLength=1,maxLength=8000)
    short=dict(type='string',minLength=1,maxLength=240)
    tags=dict(type='array',minItems=1,maxItems=24,items=dict(type='object',additionalProperties=False,
             required=['facet','value'],properties=dict(facet=short,value=short,aliases=dict(type='array',maxItems=8,items=short))))
    task=dict(type='object',additionalProperties=False,required=['title','scenario','tags','takeaway','breakthroughs','avoid','fast_path'],
        properties=dict(title=short,scenario=text,tags=tags,search_aliases=dict(type='array',maxItems=12,items=short),
                        takeaway=text,breakthroughs=dict(type='array',maxItems=12,items=text),
                        avoid=dict(type='array',maxItems=12,items=text),fast_path=dict(type='array',maxItems=12,items=text),
                        analogies=dict(type='array',maxItems=12,items=text),method_use=dict(type='array',maxItems=12,items=text),
                        code_jobs=dict(type='array',maxItems=8,items=dict(type='string',pattern='^[a-f0-9]{24}$'))))
    guide=dict(type='object',additionalProperties=False,required=['title','tags','case_ids','what_changed','fast_path'],
        properties=dict(title=short,scenario=text,tags=tags,search_aliases=dict(type='array',maxItems=12,items=short),
                        case_ids=dict(type='array',minItems=1,maxItems=24,items=short),what_changed=text,
                        fast_path=dict(type='array',maxItems=16,items=text),limits=text,
                        preferred_methods=dict(type='array',maxItems=24,items=short),
                        supersedes=dict(type='array',maxItems=12,items=short),
                        retired_for_this_family=dict(type='array',maxItems=24,items=dict(type='object',additionalProperties=False,
                            required=['method','reason'],properties=dict(method=short,reason=text)))))
    return task,guide
