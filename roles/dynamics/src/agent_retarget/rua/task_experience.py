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

def _read_roots(root=None):
    if root is not None:
        return (Path(root),)
    from .workbench_learning import project_skill_roots
    return tuple(p.parent/'task-experiences' for p in project_skill_roots())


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
    'task':'task','action':'task','operation':'task','semantic':'task','任务':'task','动作':'task',
    'primary-object':'primary-object','primary':'primary-object','main-object':'primary-object','主操作物':'primary-object','主对象':'primary-object',
    'secondary-object':'secondary-object','secondary':'secondary-object','counterpart':'secondary-object','functional-counterpart':'secondary-object','次要对象':'secondary-object','功能对件':'secondary-object',
    'object':'object','物体':'object','物品':'object','functional-relation':'functional-relation','physical-mechanism':'functional-relation','mechanism':'functional-relation','functional-pair':'functional-relation','功能关系':'functional-relation',
    'receiver':'receiver','receiving-object':'receiver','接收物':'receiver','support':'support','support-object':'support','支撑':'support','tool':'tool','tool-object':'tool','工具':'tool',
    'material-shape':'material-shape','shape':'material-shape','材料形状':'material-shape','method-type':'method-type','方法类型':'method-type',
    'operation-direction':'operation-direction','direction':'operation-direction','操作方向':'operation-direction',
    'contact':'contact','手物关系':'contact','geometry':'geometry','几何困难':'geometry','failure':'failure','failure-mode':'failure','失效模式':'failure',
    'technique':'technique','control-strategy':'technique','control':'technique','控制方法':'technique','embodiment':'embodiment','手型':'embodiment','input-mode':'input-mode','输入模式':'input-mode','phase':'phase','阶段':'phase'}
def _facet_name(value):
    key='-'.join(value.casefold().replace('_','-').split())
    return FACET_ALIASES.get(key,key)


def normalize_tags(tags):
    out=[];seen={}
    for tag in tags:
        facet=_facet_name(tag['facet'])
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
    task=dict(task,tags=normalize_tags(task.get('tags',[])))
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
    record=_write(root,'code',dict(source_id=source_id,job=job,reason=request.get('reason'),
        **(dict(input_order=list(request.get('inputs',{}))) if remember_order else {}),
        source_stage='reference.native_operation',**{k:request[k]for k in ('declared_outputs','control_output','control_parent','timeout_s','scene_handle','kinematic_candidate','installed_prelude_check','shared_code','reused_job','input_aliases')if k in request},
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

def _linked_source_code(root,source_id,route):
    rows={}
    for home in _read_roots(root):
        for item in _source_code(home,source_id,route):
            rows.setdefault(item['id'],item)
    return list(rows.values())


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
    data={}
    from .library_catalog import bulk
    for home in _read_roots(root):
        packed=bulk(home,0)
        if packed is not None:
            data.update(packed)
            continue
        stamp=tuple((home/p).stat().st_mtime_ns if (home/p).is_dir() else None for p in ('cases','guides','.owners'))
        data.update(_cached_catalog(home,stamp))
    return data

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
    object_fields=('object','物体','物品','object-name','object-type','functional-counterpart','primary-object','secondary-object','counterpart','receiver','support','tool')
    semantic=semantic+('operation-direction','direction','操作方向')
    def facet(x):
        return _facet_name(x['facet'])
    labels=' '.join(_tagstring(x) for x in t['tags'] if facet(x) in semantic)
    objs=' '.join(_tagstring(x) for x in t['tags'] if facet(x) in object_fields)
    physics=' '.join(_tagstring(x) for x in t['tags'] if facet(x) not in semantic+object_fields+('record-status','source-phase'))
    title=t['title'].removeprefix('Original owner record: ')
    phrases=' '.join([title,*t.get('search_aliases',[])])
    return labels,objs,physics,phrases

@lru_cache(maxsize=8)
def _verified_entity_rows(path, expected, stamp):
    raw=Path(path).read_bytes()
    if digest(raw)!=expected:raise ValueError('Source entity roles do not match the reviewed task card')
    card=json.loads(raw).get('card',{})
    return tuple(dict(entity_id=e['id'],name=e['name'],roles=e.get('roles',[]))
                 for e in card.get('entities',()) if isinstance(e,dict) and 'id' in e and 'name' in e)


def _entity_roles(op, current_targets=None, inputs=None, phase_id=None):
    # The reviewed source card already carries names and roles. Do not turn
    # its evidence prose (or opaque object IDs) into another object taxonomy.
    entities=op.get('entities')
    # Use the existing, verified task card mount. Do not add an evolving field
    # to the frozen source context of an in-flight role.
    card=(inputs or {}).get('task_card.json')
    expected=op.get('task_card_sha256')
    if not entities and card and expected:
        try:
            path,receipt=card
            path=Path(path)
            if receipt and receipt.get('sha256') not in (None,expected):
                raise ValueError('Source task card mount identity differs')
            stat=path.stat()
            entities=_verified_entity_rows(str(path),expected,(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
        except (OSError,ValueError,KeyError,TypeError):pass
    entities=entities or (current_targets or {}).get('entities') or []
    if phase_id:
        phase=next((x for x in op.get('phases',()) if x.get('id')==phase_id),{})
        relevant=set((phase.get('object_goal') or {}).get('entities',()))
        selected=[x for x in entities if x.get('entity_id') in relevant]
        if any(set(x.get('roles',()))&{'manipulated','tool','target'} for x in selected):
            entities=selected
    def names(roles):
        return ' '.join(x.get('name','') for x in entities if set(x.get('roles',[]))&roles)
    pri=names({'manipulated','target'})
    tool=names({'tool'})
    # Receiver and stationary support are distinct. A common mat should
    # never manufacture identity of two functional counterparts.
    return dict(primary=pri or tool,counterpart=names({'receiver','reference','fixture'}),
                support=names({'support'}),tool=tool)


def _row_roles(t):
    primary=[];counterpart=[];support=[];tool=[]
    for tag in t.get('tags',[]):
        k=_facet_name(tag['facet'])
        if k=='primary-object':primary.append(_tagstring(tag))
        if k in ('secondary-object','receiver'):counterpart.append(_tagstring(tag))
        if k=='support':support.append(_tagstring(tag))
        if k=='tool' and not re.search(r'\.py\b|workbench:|[\w]+\(\)',tag['value']):tool.append(_tagstring(tag))
    return dict(primary=' '.join(primary),counterpart=' '.join(counterpart),support=' '.join(support),tool=' '.join(tool))


def _directions(value):
    """Recognize explicit directional relations, including phrasal actions.

    This is search evidence, not a task classification or a physics rule.
    Keep independent actions in multi-step source statements.
    """
    txt=str(value or '').casefold()
    directional=re.sub(r'\b(?:the|a|an|its|their|rotate)\s+(open|closed|opened)\s+(?=[a-z])',' ',txt)
    # Hands retreating after a completed insertion is not object extraction.
    directional=re.sub(r'\b(?:withdraw|withdraws|withdrawal|withdrawing|withdrawn)\s+(?:(?:the|both|left|right|their|his|her)\s+)*(?:hands?|digits?|fingers?|view)\b',' ',directional)
    groups={
        'mate':('insert inserts inserted inserting insertion seat seated seating connect connects connecting mating tighten tightens tightening','插入 插接 接入 放入 拧紧'),
        'separate':('extract extracts extracted extracting extraction disconnect disconnects disconnecting detach detached detaching unplug unplugs unplugging removal remove removes removed removing withdraw withdraws withdrawing uncap uncaps uncapping uncover uncovers retrieve retrieves retrieving retrieval unscrew unscrews unscrewing loosen loosens loosening','拔出 分离 揭盖 取出 拧开'),
        'open':('open opens opening opened uncap uncaps uncover uncovers','打开 揭盖'),
        'close':('close closes closed closing closure shut shuts sealing seal capping recap recaps','关闭 合上 盖回')}
    found={k for k,(eng,cn) in groups.items() if words(directional).intersection(eng.split()) or any(x in txt for x in cn.split())}
    # Direction around a named receiving relation, not generic motion.
    # Bounded tokens allow "takes the blue mouse out of the drawer", but
    # cannot bridge sentences or unrelated comma/semicolon-separated actions.
    if re.search(r'\b(?:take|takes|taking|took|pull|pulls|pulled|pulling|lift|lifts|lifted|lifting|draw|draws|drawing|retrieve|retrieves)\b(?:[ \t]+[a-z0-9_-]+){0,9}[ \t]+(?:out\b|from\b)',directional):
        found.add('separate')
    if re.search(r'\b(?:put|puts|putting|place|places|placing|placed|deposit|deposits|depositing|deposited|load|loads|loading|loaded|set|sets|setting|return|returns|returning|returned)\b(?:[ \t]+[a-z0-9_-]+){0,9}[ \t]+(?:into\b|inside\b|in\b)',directional):
        found.add('mate')
    if re.search(r'\b(?:screw|screws|screwing|thread|threads|threading)\b(?:[ \t]+[a-z0-9_-]+){0,9}[ \t]+onto\b',directional):
        found.update(('mate','close'))
    return found


# Appearance-only tokens are not proof of object identity. Preserve them for
# broad keyword search, not the direct primary/counterpart match.
_APPEARANCE=words('red white blue black yellow orange green brown gray grey purple pink dark light pale clear transparent colored colour color metallic silver gold small large tiny big thin thick short long upright tilted open closed empty full old new')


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


def search(query, *, root=None, limit=4, route='operation', context='', roles=None, _explicit=False):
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
    generic_parts=words('lid cap cover knob rim handle base mat deck surface panel side part piece frame end housing support block top bottom receiving region terminal contact mouth neck wall raised opening edge material face container item shape tray fixture receiver body tip head outer inner station pad pads solid')
    object_noise=words('grip grasp lift lifting raise raising clear clearance opposed remove placing insertion closing opening carry withdrawal retention retained turn pinch release pull push rotate rotation moving movement finger hand')
    uninformative_forms={x for v in object_noise for x in _forms(v)}
    part_forms={x for v in generic_parts for x in _forms(v)}
    query_dirs=_directions(query)
    if require or blocked:
        query_dirs=(query_dirs-{'open','close'})|require
        if re.search(r'\b(?:usb|plug|connector)[ -]+withdrawal\b',lookup):query_dirs.add('separate')
    # Distinct semantic task verbs should not turn shared object identity into
    # a direct solution for another function (weighing a ring vs stacking it).
    functional_verbs=('weigh tare measure-weight','stack stacking','pour pouring decant','cut slice chop','shake stirring stir','fold folding')
    selected_verbs=[v for v in functional_verbs if _overlap(q,v)]
    def distinctive(ws):return {w for w in ws if not (_forms(w)&generic_forms)}
    def object_evidence(ws):
        return {w for w in distinctive(ws) if w not in _APPEARANCE and not (_forms(w)&(part_forms|uninformative_forms))}
    roles=roles or {}
    primary_query=words(roles.get('primary',''))
    counterpart_query=words(roles.get('counterpart',''))
    query_object_terms=object_evidence(primary_query or q)
    query_counterpart_terms=object_evidence(counterpart_query)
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
    primary_hits=matcher(query_object_terms)
    other_hits=matcher(query_counterpart_terms)
    original_title=False
    for ident,(labels,objs,physics,title) in fields.items():
        own_title=bool(require or blocked) and _task(data[ident])['title'].removeprefix('Original owner record: ').casefold()==query.casefold()
        if own_title:original_title=True
        row=data[ident];t=_task(row)
        label_hits=direct_hits(labels);object_hits=direct_hits(objs);text_hits=direct_hits(title)
        physical_hits=all_hits(physics)
        context_hits=extra_hits(labels+' '+objs+' '+title)
        label_anchor=distinctive(label_hits);object_anchor=distinctive(object_hits);text_anchor=distinctive(text_hits)
        row_roles=_row_roles(t)
        role_object_hits=primary_hits(row_roles['primary'] or objs)
        role_counterpart_hits=other_hits(row_roles['counterpart'])
        tool_hits=object_evidence(_overlap(words(roles.get('tool','')),row_roles['tool']))
        support_hits=object_evidence(_overlap(words(roles.get('support','')),row_roles['support']))
        object_core=object_evidence(role_object_hits)
        explicit_primary=bool(object_evidence(words(row_roles['primary'])))
        row_tool_terms=object_evidence(words(row_roles['tool']))
        query_tool_terms=object_evidence(words(roles.get('tool','')))
        row_counterpart_terms=object_evidence(words(row_roles['counterpart']))
        counterpart_agrees=bool(object_evidence(role_counterpart_hits))
        # For old tags with no role annotation, require a real object match
        # in the object labels. The title-only fallback is for truly untagged
        # records, never enough to override authored entity labels.
        if not objs and not row_roles['primary']:
            object_core=object_evidence(primary_hits(title))
        # Some source roles use names like "small object"; use the task
        # statement only when these provide no discriminating word.
        if not query_object_terms:
            object_core=object_evidence(_overlap(object_evidence(q),row_roles['primary'] or objs or title))
        semantic_hits=bool(label_hits or text_hits)
        title_actions=labels+' '+title
        row_dirs=_directions(_affirmed(title_actions.casefold()) if require or blocked else title_actions)
        contradictions=any((a in query_dirs and b not in query_dirs and b in row_dirs and a not in row_dirs)
                           or (b in query_dirs and a not in query_dirs and a in row_dirs and b not in row_dirs)
                           for a,b in (('mate','separate'),('open','close')))
        # A generic verb or a common physical word alone cannot define a task family.
        # Require actual salient semantic evidence from the primary task text.
        direct=bool(object_core and semantic_hits)
        # Direct matching has positive entity evidence; a common part or
        # generic physical verb remains an analogy even with high text overlap.
        # A genuinely matching authored task phrase without entity metadata
        # may still be a direct task for records which omit object labels.
        phrase_match=False
        if q and not (label_hits or object_hits or text_hits or physical_hits):continue
        score=(5*val(object_anchor)+4*val(label_anchor)+2*val(label_hits-label_anchor)
               +3*val(text_anchor)+.7*val(text_hits-text_anchor)+.45*val(context_hits)
               +5*val(object_core)+2*val(role_counterpart_hits)+val(tool_hits)+.5*val(support_hits))
        # Whole authored task phrase is stronger than generic prose overlap.
        task_alias=[t['title'].removeprefix('Original owner record: '),*t.get('search_aliases',[]),*[x['value'] for x in t['tags'] if x['facet'].casefold() in ('task','operation','semantic','任务','动作')]]
        for value in task_alias:
            phrase=' '.join(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',value.casefold()))
            if phrase and len(words(phrase))>=2 and (phrase in norm_query or (norm_query in phrase and len(q)>=2)):
                score+=8;phrase_match=True;break
        # A structured object label is authoritative for task-family matching.
        # Common part terms (lid, cap, handle) alone are an analogy, not the same task.
        if not (objs or row_roles['primary']):
            # When an old record never labels its manipulated object, a title
            # mention could be its container, tool or background. Demand
            # positive action evidence in addition to that noun.
            action_words=words(GENERIC_ACTIONS+' cut fold pour stir screw unscrew wipe weigh scrape separate rotate')
            action_match=bool(_overlap(q&action_words,labels+' '+title))
            direct=bool((direct and (action_match or query_dirs&row_dirs or (label_hits-object_core-_APPEARANCE))) or
                        (phrase_match and len(object_evidence(q))>=1))
        if explicit_primary and not object_core:direct=False
        # A labelled different functional counterpart is useful analogy, not
        # "same task". With legacy or unlabelled cards, do not infer conflict.
        if row_counterpart_terms and query_counterpart_terms and not counterpart_agrees:
            direct=False
        if row_tool_terms and query_tool_terms and not tool_hits:direct=False
        if objs and not object_core:direct=False
        if contradictions or (query_dirs and row_dirs and not query_dirs&row_dirs):
            direct=False;score-=4
        if direct and (require or blocked) and not own_title:
            entities=words(objs+' '+title)
            if blocked&entities and row_dirs&{'open','close'}:direct=False
            if require and not ((require&row_dirs and assemblies&entities) or (query_dirs-require)&row_dirs):direct=False
        if selected_verbs and not any(_overlap(words(labels+' '+title),v) for v in selected_verbs):
            direct=False
        # Physical resemblance is not equivalence of opposite actions. Keep
        # valid cross-task analogies, but prefer same-direction when possible.
        analogy_score=val(physical_hits)+.25*score
        if query_dirs and row_dirs:
            analogy_score+=8 if query_dirs&row_dirs and not contradictions else -8
        c=card(row,route=route)
        c['matched']=dict(task_terms=sorted(text_hits),task_label_terms=sorted(label_hits),object_terms=sorted(object_hits),physical_terms=sorted(physical_hits),context_terms=sorted(context_hits),primary_entity_terms=sorted(object_core),counterpart_entity_terms=sorted(role_counterpart_hits),tool_terms=sorted(tool_hits),support_terms=sorted(support_hits))
        if row['kind']=='guide':
            (guides if direct else analogical_guides).append((score if direct else analogy_score,ident,c))
        else:
            c['actionable_experience'],counterexample=_case_usefulness(row)
            if counterexample:
                # Human-rejected or material residual examples teach what
                # failed, never auto-promote their original solver.
                if direct or physical_hits or object_core:
                    c['counterexample']=True
                    archive.append((score,ident,c))
            elif direct and c['actionable_experience']:semantic.append((score,ident,c))
            elif direct:archive.append((score,ident,c))
            elif physical_hits or text_anchor or object_anchor:analogical.append((analogy_score,ident,c))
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
            k=(_facet_name(tag['facet']),tag['value']);counts[k]=counts.get(k,0)+1
    return dict(tags=[dict(facet=k[0],value=k[1],records=n) for k,n in sorted(counts.items())])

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
        for home in _read_roots(root):
            path=home/'codes'/(key+'.json')
            if not path.is_file():continue
            try:return describe_code(dict(record=_read_record(path,'code')),root)
            except (OSError,ValueError) as error:raise ValueError('Historical code record unavailable: '+str(error)) from error
        raise ValueError('Historical code record unavailable: '+name)
    if name.startswith('task-find:'):
        from .library_index import narrow_lookup
        return narrow_lookup(search(name.removeprefix('task-find:').strip(),root=root,route=route,_explicit=True))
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
            ancestry={name};previous=row['origin'].get('supersedes_case')
            while previous and previous not in ancestry and previous in data and data[previous]['kind']=='case':
                ancestry.add(previous)
                previous=data[previous]['origin'].get('supersedes_case')
            result['related_active_guides']=[card(r,route=route) for k,r in data.items() if r['kind']=='guide' and k not in superseded and ancestry.intersection(r['guide']['case_ids'])][:4]
            if row['origin'].get('task_code_ids'):
                result['historical_code_ids']=row['origin']['task_code_ids']
        from .library_index import view, linked_code, record_allowed, eligible, projection
        index=view(data,root)
        result=index.enrich(result,name,route)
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
                lambda:_linked_source_code(root,source,route)) if current else []
        return result
    raise ValueError('Choose task-find:<question>, task-tag:<facet>:<value>, task-tags or an exact task record')

def _tag_value(value):
    return ' '.join(value.replace('-', ' ').replace('_', ' ').casefold().split())


def _case_usefulness(row):
    task=row['task']
    owned_walkthrough=bool(task.get('fast_path') and task.get('breakthroughs'))
    has_code=any(isinstance(method,dict) and method.get('code') for method in row.get('skills',[]))
    counterexample=row['origin'].get('evidence_grade') in (
        'low_quality_counterexample','counterexample','original_functional_closeout_with_quality_residuals_not_exemplar')
    actionable=bool((owned_walkthrough or has_code) and not counterexample
                    and not task['title'].startswith('Original owner record:'))
    return actionable,counterexample


def _statement(value):
    if isinstance(value,dict):
        return str(value.get('statement') or value.get('activity') or value.get('title') or '')
    return str(value or '')

def _successors(entries):
    # A proven repair may explicitly link its predecessor. Prefer it only
    # for the same invocation contract and transfer scope, not any historical
    # adaptation with a source_job link. All exact IDs remain readable.
    repairs={}
    for name,(_,row) in entries.items():
        src=row.get('source_job') or {}
        parent=src.get('parent_skill') or (row.get('transfer') or {}).get('parent_skill') or row.get('supersedes')
        qualification=src.get('qualification_sha256')
        if not (parent in entries and qualification):continue
        try:
            if digest((entries[name][0]/'QUALIFIED.json').read_bytes())!=qualification:continue
        except OSError:continue
        old=entries[parent][1]
        argv=list(row.get('example_argv') or ())
        if (row.get('supersedes')==parent and row.get('name')==old.get('name')
                and argv.count('--initialization')==1):
            i=argv.index('--initialization')
            if argv[i:i+2]==['--initialization','/inputs/compiled_INITIALIZATION.npz']:
                del argv[i:i+2]
        if (argv!=old.get('example_argv') or
            row.get('declared_outputs')!=old.get('declared_outputs') or
            (row.get('transfer') or {}).get('mechanism')!=(old.get('transfer') or {}).get('mechanism')):continue
        repairs.setdefault(parent,[]).append(name)
    # Multiple incomparable branches are not a default replacement.
    return {old:names[0] for old,names in repairs.items() if len(names)==1}


def _preferred_name(name, replacements):
    seen=set()
    while name in replacements and name not in seen:
        seen.add(name);name=replacements[name]
    return name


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

def initial_shelf(context, route='operation', root=None, workbench=None, *, _entries=None, _results=None, _inputs=None):
    op=context.get('source_operation') or {}
    if not isinstance(op,dict):op={'activity':str(op)}
    source=context.get('source_task') or context.get('task_card') or {}
    # The primary query is the author's actual task statement, not str(dict)
    # with "frames", "authority", or a generic protocol prompt.
    query=next((x for x in (_statement(op.get('activity')),_statement(source),_statement(context.get('task')),_statement(context.get('prompt'))) if x),'')
    extra=' '.join(x for x in (_statement(op.get('object_objective')),_statement(op.get('operation_narrative')),str(context.get('method_focus') or '')[:350]) if x)
    try:inputs=_inputs if _inputs is not None else (getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else None)
    except (OSError,ValueError,KeyError,TypeError):inputs={}
    if context.get('_method_probe'):
        context=dict(context,_method_probe=available_method_probe(context,inputs))
    roles=_entity_roles(op,context.get('round_object_targets'),inputs,context.get('_method_phase'))
    results=_results if _results is not None else search(query,root=root,limit=2,route=route,context=extra,roles=roles) if query else {}
    from .library_index import initial_experience
    results=initial_experience(context,results,route,root,workbench)
    if route=='operation' and context.get('_method_phase') and _results is None:
        from .library_policy import phase_experience
        results=phase_experience(context,results,roles,root)
    if route=='prelude':
        lookup=dict(tool='search_prelude_skills',arguments={'query':'<task or physical analogy>'})
    else:
        lookup=dict(tool='read_operation_method',arguments={'name':'task-find:<task or physical analogy>'})
    entries={}
    if workbench is not None and route=='operation':
        from .workbench_learning import promotion_methods
        entries=promotion_methods() if _entries is None else _entries
    replacements=_successors(entries)
    current=ready_methods(query,workbench,search_results=results,focus=context.get('method_focus'),roles=roles,
                          probe=context.get('_method_probe'),_entries=entries,_replacements=replacements,_inputs=inputs) if route=='operation' else []
    current_ids={m['name'] for m in current}
    direct_retired={r['method'] for g in results.get('active_guides',[]) for r in g.get('retired_for_this_family',[])}
    direct_preferred={m for g in results.get('active_guides',[]) for m in g.get('preferred_methods',[])}
    direct_retired-=direct_preferred
    intake=context.get('task_experience') or {}
    intake_ids={r.get('id') for key in ('similar_cases','active_guides','archive_cases','analogical_cases','analogical_guides') for r in intake.get(key,[])}

    from .library_index import linked_code
    def short(items, executable=True):
        out=[]
        for x in items:
            row=dict(id=x['id'],title=x['title'],open=x['open'])
            if x['id'] in intake_ids:
                # The whole-task shelf already gives the walkthrough.
                row['intake_record']=True
            else:
                row.update(takeaway=x.get('takeaway'),first_action=x.get('first_action'))
            if not executable:
                row['role']='Counterexample or historical analogy; open on demand, not an executable recommendation'
            if x.get('task_group'):row['task_group']=x['task_group']
            names=x.get('preferred_methods') or x.get('skills') or []
            names=list(dict.fromkeys(_preferred_name(n,replacements) for n in names if isinstance(n,str) and n.startswith('workbench:') and n not in direct_retired))
            if names and executable and route=='operation':
                # Exactly one invocation card per method in current_methods.
                # Case/guide cards are concise navigation, not another set of
                # the same source scripts, example argv and role templates.
                selected=next((n for n in names if n in current_ids),None)
                if selected:
                    row['preferred_method']=selected
                    row['method']={'name':selected,'open':{'tool':'read_operation_method','arguments':{'name':selected}},'invocation_already_shown':True}
                elif not row.get('intake_record'):
                    row['method_links']=[{'tool':'read_operation_method','arguments':{'name':n}} for n in names[:2]]
            if executable and (x.get('source_id') or results.get('_phase_objects')) and not row.get('intake_record'):
                # An explicit case code address remains usable without a legacy source alias.
                code=linked_code(x,root,route,lambda:_linked_source_code(root,x['source_id'],route) if x.get('source_id') else [])
                if code:
                    row['historical_code']=[{k:v[k] for k in ('id','reason','phase_id','open','code_files') if k in v} for v in code[:2]]
            out.append(row)
        return out
    guides=short(results.get('active_guides',[])[:1])
    cases=short(results.get('similar_cases',[])[:1])
    has_direct=bool(guides or cases)
    if _results is not None:
        from .library_index import scoped_inputs
        scoped_inputs(_results,inputs=inputs or {},root=root)
    from .library_policy import intake,compact_shelf
    shelf=dict(query=query,lookup=lookup,similar_cases=cases,**intake(context,results,root,route,card,workbench,inputs=inputs),
        current_methods=current,
        active_guides=guides,archive_cases=short(results.get('archive_cases',[])[:1],False),
        analogical_cases=short(results.get('analogical_cases',[])[:0 if has_direct else 1],False),
        analogical_guides=short(results.get('analogical_guides',[])[:0 if has_direct else 1],False),
        use='Use or edit relevant methods with run_case_skill and the shown selections. current_methods contains additional bound calls. History is optional.')
    active=context.get('method_focus')or context.get('task')
    if isinstance(active,str) and 0<len(active)<1100 and ':'not in active and not results.get('matched_method_title'):
        from .library_index import _unrelated
        if _unrelated(active) and not shelf.get('similar_cases') and not shelf.get('active_guides'):
            shelf.pop('methods',None)
            shelf.pop('probe_python',None)
    if context.get('_method_probe'):
        from .library_policy import phase_invocations
        shelf['current_methods']=phase_invocations(current,shelf.get('methods',()),context['_method_probe'],context,inputs)
    shelf=compact_shelf(shelf)
    if any(m.get('tool')=='run_case_skill' and m.get('kind')=='script' and m.get('control_reference')
            and m.get('select')==[] and not m.get('arguments') for m in shelf.get('methods',())):
        shelf['use']=('For a bound control script m, use or edit '
                      'run_case_skill(name=m["name"],control_reference=m["control_reference"],request=m.get("request",{}),reason=purpose,wait_s=30). '
                      'Use current_methods for bound probes. History is optional.')
    return shelf

def owner_method_focus(context, notes=None, observation=None, recovery=None, history=()):
    """Advisory recommendation scope, never select a physical phase or parent."""
    op=context.get('source_operation') or {}
    ids={str(row['id']).casefold():row['id'] for row in op.get('phases',[]) if row.get('id')}
    if not ids:return None,None
    notes=notes or {}
    focus=notes.get('focus') or notes.get('next_question')
    if not focus and history:
        # The owner already states the physical question in a workbench call.
        # A completed tool attempt can express intent even if its fit failed.
        for call in reversed(history[-1].get('execution',{}).get('tool_calls',[])):
            if (call.get('name') or call.get('tool')) not in ('run_case_command','run_case_skill'):
                continue
            if not call.get('feedback',{}).get('ok'):
                continue
            args=call.get('arguments') or call.get('kwargs') or {}
            reason=args.get('reason')
            if isinstance(reason,str) and _overlap(words(reason),' '.join(_PHYSICAL_TERMS)):
                focus=reason[:350]
                break
    # Explicit owner phase mentions take precedence over a default camera
    # phase. Ordinary English phase labels (e.g. "turn") are ambiguous.
    for note in (notes.get('focus'),notes.get('next_question')):
        text=str(note or '').casefold()
        found={value for key,value in ids.items() if
               re.search(r'(?<![a-z0-9])'+re.escape(key)+r'(?![a-z0-9])',text)
               and (re.fullmatch(r'p(?:h)?[0-9][0-9a-z_]*',key) or
                    re.search(r'(?:phase|node|event)[ _:#-]+'+re.escape(key)+r'(?![a-z0-9])',text))}
        if len(found)==1:return next(iter(found)),focus
    # A committed experiment/controlled draft records the real phase.
    # Only use successful calls; a rejected proposal is not evidence.
    uses={'probe_operation_control_window','stage_operation_control_probe','run_operation_draft_diagnostic'}
    for round_row in reversed(history[-3:]):
        for call in reversed(round_row.get('execution',{}).get('tool_calls',[])):
            name=call.get('name') or call.get('tool')
            result=call.get('feedback',{})
            if name not in uses or not isinstance(result,dict) or not result.get('ok'):continue
            args=call.get('arguments') or call.get('kwargs') or {}
            if not isinstance(args,dict):continue
            pid=args.get('phase_id') or (args.get('observe') or {}).get('phase_id')
            if pid in ids.values():return pid,focus
    for probe in (recovery or {}).get('latest_real_control_probes',[]):
        if probe.get('phase_id') in ids.values():return probe['phase_id'],focus
    pid=(observation or {}).get('phase_id')
    return (pid if pid in ids.values() else None),focus


def method_probe_hint(phase_id, recovery):
    """Use the newest matching receipt, including the compact recovery layout.

    This is a projection of the owner's measurement. The Workbench still
    checks the full preflight, seal and bytes on use. Never read files here.
    """
    if not phase_id or not isinstance(recovery,dict):return None
    rows=recovery.get('latest_real_control_probes') or ()
    r=next((x for x in rows if isinstance(x,dict) and x.get('phase_id')==phase_id),None)
    if not r or not all(isinstance(r.get(k),str) and re.fullmatch('[0-9a-f]{64}',r[k])
                        for k in ('preflight_id','probe_id')):return None
    if recovery.get('staged_preflight') not in (None,r['preflight_id']):return None
    actions=r.get('probe_actions') or {}
    if not isinstance(actions,dict):return None
    top=r.get('workbench_inputs')
    nested=actions.get('workbench_inputs')
    if top and nested and top!=nested:return None
    mounts=top or nested
    if not isinstance(mounts,dict) or not mounts:return None
    prefix='probe_'+r['preflight_id'][:20]+'_'+r['probe_id']+'_'
    for role,record in mounts.items():
        if not isinstance(role,str) or not isinstance(record,dict):return None
        handle=prefix+role
        if (record.get('handle')!=handle or record.get('mount_path','/inputs/'+handle)!='/inputs/'+handle
                or not isinstance(record.get('sha256'),str) or not re.fullmatch('[a-f0-9]{64}',record['sha256'])):return None
    if r.get('control_archive') and r['control_archive']!=mounts.get('result.json'):return None
    return dict(r,workbench_inputs=mounts)


def method_evidence_question(focus):
    """Keep affirmative clauses for the advisory source and method hints."""
    q=str(focus or '').casefold()[:1300]
    q=re.sub(r'(?:不用|别看|别用|不看|不查|不考虑|不要|无需|不需要|不是问|不算|不重建|忽略|跳过|\b(?:ignore|skip|without|do not|don.t|instead of|rather than)\b)[^，。！？；,;.\n]*','',q)
    return re.sub(r'\bnot\s+(?:(?:an?|the)\s+)?(?:estimate|demand|reconstructed|recorded|measured|required|desired|target|feasibility|torque|friction)\b[^,;.\n]*','',q)


def _other_probe(focus, probe):
    """An owner-named witness can veto a default. Never resolve an abbreviation here."""
    if not probe:return False
    text=method_evidence_question(focus)
    tags=re.findall(r'(?<![a-z0-9])probe_[0-9a-f]{20}_([0-9a-f]{64})(?:_|\b)',text)
    label=r'(?:\bprobes?(?:_id)?\b|探针|试控)\s*(?:id|编号|号)?\s*[:：#=]?\s*[`\'"]?'
    code=r'([0-9a-f]{4,64})(?![a-z0-9])'
    pair=code+r'\s*(?:or|and|vs\.?|与|和|或|及|、|[,/])\s*'+code
    tags+=re.findall(label+code,text)
    for group in re.findall(label+pair,text)+re.findall(r'(?<![a-z0-9])'+pair+r'(?=\s*(?:probes?\b|探针|试控))',text):
        tags.extend(group)
    tags+=re.findall(r'(?:\b(?:measured|recorded|witnessed)\s+|实测\s*)([0-9a-f]{4,64})'
                     r'(?=\s*(?:pads?|contacts?|poses?|states?|loads?|grip|wrenches?)\b|\s*的?(?:指垫|接触|姿态|状态|载荷|握持))',text)
    return any(not str(probe.get('probe_id') or '').startswith(tag) for tag in tags
               if len(tag)==64 or (not tag.isdigit() and not tag.isalpha()))


def skip_method_probe(focus,probe=None):
    """A negated selection must not share the positive selection's cached card."""
    if _other_probe(focus,probe):return True
    if re.search(r"\b(?:skip|ignore|without|no|do not use|don't use) (?:the |a |this |current )?(?:probe|trial window)\b|(?:不用|别用|别看|忽略|不要|不看|不使用|跳过)(?:使用|用|看)?(?:这次|当前|已有)?(?:试控|探针|短窗)",str(focus or ''),re.I):
        return True
    q=method_evidence_question(focus)
    return bool(re.search(r'\b(?:draft|replay|mj_forward)\b|草稿|复演|回放|重放|重建|重算|\b(?:recomput|reconstruct)\w*\b.{0,80}\b(?:poses?|endpoints?|states?)\b',q))


def available_method_probe(context,inputs):
    """Do not reinterpret a draft, replay or explicit selection as a new probe."""
    supplied=context.get('_method_probe')
    if not supplied or context.get('stage') not in (None,'reference.native_operation'):return None
    r=method_probe_hint(context.get('_method_phase'),dict(latest_real_control_probes=[supplied]))
    if not r:return None
    current=context.get('current') or {}
    if not isinstance(current,dict):return None
    focus=str(context.get('method_focus')or'')
    if skip_method_probe(focus,r):return None
    if current.get('draft_id') or context.get('draft_id'):
        if not re.search(r'\bprobe\b|短窗|试控|探针',focus,re.I):return None
    identity={k:r[k]for k in ('preflight_id','probe_id')}
    explicit=current.get('selected_record')
    if explicit is not None:
        if not isinstance(explicit,dict) or any(explicit.get(k)!=v for k,v in identity.items()):return None
        if explicit.get('phase_id') not in (None,r['phase_id']):return None
        if explicit.get('workbench_inputs') and explicit['workbench_inputs']!=r['workbench_inputs']:return None
    for c in (current,current.get('request')or{}):
        if not isinstance(c,dict) or c.get('probes') or c.get('probe') not in (None,identity):return None
        if c.get('probe_id') and any(c.get(k)!=v for k,v in identity.items()):return None
        if c.get('phase_id') not in (None,r['phase_id']):return None
        if c.get('object_id') and c['object_id']!=r.get('object_id'):return None
    for item in r['workbench_inputs'].values():
        meta=(inputs or {}).get(item['handle'])
        if isinstance(meta,(tuple,list)) and len(meta)==2:meta=meta[1]
        if isinstance(meta,dict) and any(meta.get(k) not in (None,v)
                for k,v in dict(identity,sha256=item['sha256']).items()):return None
    return r


def phase_shelf(context, phase_id, workbench=None, root=None, focus=None, probe=None):
    op=context.get('source_operation') or context.get('source') or {}
    phase=next((x for x in op.get('phases',[]) if x.get('id')==phase_id),None)
    if not phase:return {}
    goal=phase.get('object_goal') or {}
    node=' '.join(x for x in (phase.get('label'),_statement(goal.get('change'))) if x)
    task=_statement(op.get('activity')) or node
    # Keep the task's actual entity roles and task statement when entering
    # another node. Use the node description for local context, not as a new
    # semantically different task.
    # A source check can already describe the unresolved physical question.
    # Never supersede the owner's focus or imply a current object or control selection.
    intake=context.get('task_experience') or {}
    if not focus and not intake.get('methods') and not intake.get('current_methods'):
        pending={s.strip() for group in op.get('phase_goal_index') or () if isinstance(group,dict) and group.get('phase_id')==phase_id
                 for check in group.get('checks') or () if isinstance(check,dict)
                 and isinstance(s:=check.get('expected'),str) and 0<len(s)<=180
                 and re.search(r'(?:待(?:查|核实|核验|检查|测量)|\b(?:to be checked|needs (?:verification|checking)))\s*[。.!?！？]?\s*$',s,re.I)
                 and not re.search(r'无需|不要|不必|禁止|不再|不做|忽略|排除|跳过|\b(?:not|no|never|avoid|skip|ignore)\b',s,re.I)}
        if len(pending)==1:focus=node+' '+next(iter(pending))
    node_context=dict(op,activity=task)
    if node:node_context['operation_narrative']=node
    shelf=initial_shelf(dict(context,_method_phase=phase_id,_method_probe=probe,method_focus=focus or node,source_operation=node_context),root=root,workbench=workbench)
    return dict(query=node or task,phase_id=phase_id,similar_cases=shelf['similar_cases'][:1],active_guides=shelf['active_guides'][:1],
                analogical_cases=shelf['analogical_cases'][:1],analogical_guides=shelf['analogical_guides'][:1],
                **({'probe_python':shelf['probe_python']} if shelf.get('probe_python')else {}),
                **({'methods':shelf['methods']} if shelf.get('methods')else {}),lookup=shelf['lookup'],current_methods=shelf['current_methods'],
                use='Optional scoped methods for the current question; exact historical code remains readable/adaptable.')

_PHYSICAL_TERMS=words('grasp pinch opposition opposed slip sliding slipping drift clearance collision blockage contact load torque wrench friction support retain release approach interference material station seating hinge alignment insertion axis acquisition acquire opening extraction pulling pull carry landing receiver withdrawal force reaction measure trace window preload drive actuator 失托 滑移 净空 干涉 对夹 抓握 腕指 力矩 承托')
_FOCUS_NOISE=words('verify check compare inspect locate identify diagnose assess preserve keep still current actual first earlier later before after through source same retained target trial measured test assess estimate evidence reference do not avoid')|_APPEARANCE


def method_focus_key(phase_id, focus, evidence=None):
    # Phrasing and timestamps do not constitute a different method need.
    # Retain a fallback for new problems whose words are not in the current
    # library vocabulary; do not force a fixed task taxonomy.
    q={w for w in words(focus or '') if not w.isdigit() and not re.fullmatch(r'[0-9a-f]{12,}',w)}
    physics=_overlap(q,' '.join(_PHYSICAL_TERMS))
    meaningful=tuple(sorted((q-_FOCUS_NOISE)|set(physics)))
    e=evidence or {}
    probe=method_probe_hint(phase_id,e)
    if skip_method_probe(focus,probe):probe=None
    return (phase_id,meaningful,tuple(sorted(_directions(focus))),
            e.get('parent_reference_version'),e.get('current_reference_version'),
            (probe['preflight_id'],probe['probe_id'],tuple(sorted(
                (k,v['sha256']) for k,v in probe['workbench_inputs'].items()))) if probe else None)


def ready_methods(query, workbench, *, limit=2, search_results=None, focus=None, roles=None, probe=None, linked_only=False,
                  _entries=None, _replacements=None, _inputs=None):
    if workbench is None:return []
    from .workbench_learning import promotion_methods,project_skill_roots
    from .operation_skill_library import project_invocation_card,_transfer_digest
    try:inputs=getattr(workbench,'named_inputs',workbench.inputs)() if _inputs is None else _inputs
    except (OSError,ValueError,KeyError):return []
    results=search_results or {}
    def linked(cards):
        return list(dict.fromkeys(m for c in cards for m in (c.get('preferred_methods') or c.get('skills') or []) if isinstance(m,str)))
    direct=linked([*results.get('active_guides',[]),*results.get('similar_cases',[])])
    analog=linked([*results.get('analogical_guides',[]),*[c for c in results.get('analogical_cases',[]) if c.get('actionable_experience') and not c.get('counterexample')]])
    retired={r['method'] for g in results.get('active_guides',[]) for r in g.get('retired_for_this_family',[])}-{m for g in results.get('active_guides',[]) for m in g.get('preferred_methods',[])}
    # Physical mechanism transfer is a separate, explicit category. A
    # generic semantic word such as outlet, cap or close is not sufficient.
    physical_terms=_PHYSICAL_TERMS
    clauses=[x.strip() for x in re.split(r'[.;。；]',str(focus or '')) if x.strip()]
    actionable=[x for x in clauses if not re.match(r'^(?:preserve|keep|retain|do not|avoid|no whole)\b',x.casefold())
                or re.search(r'\b(?:repair|resolve|check|measure|compare|locate|verify|assess|find|test|fit|construct|inspect|diagnose|trace|identify)\b',x.casefold())]
    focus_text=' '.join(re.split(r'\bbefore (?:changing|proceeding|advancing)\b',x,flags=re.I)[0] for x in (actionable or clauses))
    focus_terms=words(focus_text)
    passive_focus=bool(re.search(r'\bhands?[- ]clear\b|\bhand[- ]free\b|\bafter (?:hand )?release\b|撤手后|脱手后',
                                 focus_text,re.I))
    repair_grip=bool(re.search(r'\bregrasp\b|\breacquire\b|\b(?:change|repair|construct|rebuild) (?:the )?(?:opposing )?grip\b|重新抓握',
                               focus_text,re.I))
    query_terms=words(query)
    role_terms=words(' '.join((roles or {}).values()))
    physical_query={w for w in (focus_terms or query_terms) if _overlap({w},' '.join(physical_terms))}
    physical_query.update(canonical for canonical,variants in (
        ('support', 'unload unloaded unloading loses lost drop dropped falls falling weight bearing carriage carry reaction traction force load contacts'),
        ('opposed', 'opposition opposing pinch squeeze grip gripping grasp closure closing'),
        ('clearance', 'penetration overlap intersect interference collision'),
        ('alignment', 'misalignment conjugate axial seating insertion')
        ,('contact','finger fingers fingertip pad closure touch touching reaction')) if (focus_terms or query_terms)&set(variants.split()))
    rows=[]
    entries=promotion_methods() if _entries is None else _entries
    replacements=_successors(entries) if _replacements is None else _replacements
    roots=project_skill_roots()
    direct={_preferred_name(n,replacements) for n in direct if n not in retired}
    analog={_preferred_name(n,replacements) for n in analog if n not in retired}
    from .library_index import eligible,projection
    catalog_rows=projection()
    for name,(_,m) in entries.items():
        if not eligible(catalog_rows.get(name,{})):continue
        if not m.get('code') or name in retired or name in replacements:continue
        if linked_only and name not in direct:continue
        if not _transfer_digest(m):continue  # case_example, never a runnable recommendation
        applicability=m.get('applicability','')
        # Respect an actual, narrow published precondition. The old knob
        # solver demands a raised feature/neck geometry in its declared
        # specification; generic clearance/contact words cannot satisfy it.
        # Preserve it in the explicit historical lookup and analogy records.
        if ('raised knob' in applicability.casefold() and name not in direct and
                not _overlap(query_terms|focus_terms|role_terms,'knob 旋钮')):
            continue
        description=m.get('name','')+' '+applicability
        transfer=m.get('transfer') or {}
        mechanism=transfer.get('mechanism','')
        relevance=len(matches(query_terms|focus_terms,description))
        physical_hits=_overlap(physical_query,description+' '+mechanism)
        if passive_focus and re.search(r'\bpassive\b|\bhands?[- ]clear\b|\bhand[- ]free\b|撤手后|脱手后',
                                       description+' '+mechanism,re.I):
            physical_hits.add('passive')
        if 'opposition' in physical_query or 'opposed' in physical_query:
            if _overlap(words(description+' '+mechanism),'oppose opposed opposition'):
                physical_hits.add('opposed')
        # Search terms describe applicability in the published skill, not its
        # generic historical task text. Include them only for actual focus.
        if focus_terms:
            physical_hits|=_overlap(physical_query,' '.join(transfer.get('search_terms',())))
        physical=len(physical_hits)
        # A single generic contact/support word is not a persuasive transfer
        # of specialized object geometry. Otherwise a knob entry solver gets
        # presented for virtually any grip task.
        discriminating=bool(set(physical_hits)-words('contact load support grip grasp release material retain'))
        if focus_terms and name not in direct and not discriminating and physical<2 and not (probe and physical and 'control_edits.json' not in m.get('declared_outputs',[]) and 'measure-recorded-probe-support-windows' in name):continue
        # Whole-finger grip construction is valuable for establishing or
        # losing opposition/clearance, not every supported motion or opening
        # just because a generic grip word occurred in a task description.
        construct='control_edits.json' in m.get('declared_outputs',[])
        if focus_terms and construct and (not physical or (passive_focus and not repair_grip and 'passive' not in physical_hits)):continue
        if name in direct:basis='same_task_guide_or_case';rank=3
        elif name in analog and physical:basis='physical_analogy';rank=2
        elif physical and focus_terms:basis='physical_method_for_owner_focus';rank=1
        else:continue
        inv=project_invocation_card(dict(m,name=name),inputs,probe=probe,_roots=roots)
        if not inv or inv.get('status')=='case_example':continue
        adaptable=(inv['kind']=='construct_control' and inv.get('missing_current_handles')
                   and set(inv['missing_current_handles'])<=set(inv.get('arguments_to_complete',{}).get('input_overrides',{})))
        if inv.get('status') in ('runnable','needs_binding') and (not inv.get('missing_current_handles') or adaptable):
            rows.append((rank,physical,relevance,bool(inv.get('ready')),inv['kind']=='construct_control',name,inv,basis))
    # For explicit owner focus, a method that directly addresses the actual
    # physical question should precede one that merely shares task ancestry.
    rows.sort(key=lambda r:(-r[1] if focus_terms else 0,
                           -r[0],not r[3],not r[4],-r[2],r[5]))
    selected=rows[:limit]
    if probe and focus_terms and limit>0:
        # Keep one relevant method that actually knows the available probe
        # rather than advertise only higher-ranked but manually bound examples.
        # This is a discovery hint, not a mandatory calculation or choice.
        bound=[r for r in rows if r[6].get('arguments_to_complete',{}).get('probe')]
        if bound and not any(r[6].get('arguments_to_complete',{}).get('probe') for r in selected):
            selected=([bound[0]] if limit==1 else selected[:limit-1]+[bound[0]])
    return [dict(name=n,invocation=inv,recommendation_basis=basis) for _,_,_,_,_,n,inv,basis in selected]

def capability_catalog(*, _entries=None):
    from .workbench_learning import promotion_methods,project_skill_roots
    from .operation_skill_library import project_invocation_card,_transfer_digest
    entries=promotion_methods() if _entries is None else _entries
    roots=project_skill_roots()
    replacements=_successors(entries)
    from . import library_index
    records=library_index.projection() if entries else {}
    rows=[]
    equivalent={}
    for name,(_,m) in entries.items():
        # Historical examples stay discoverable by their exact ID and the
        # task archive. Do not advertise a superseded default as a choice.
        if name in replacements:continue
        invocation=(project_invocation_card(dict(m,name=name),{},_roots=roots)
                    if m.get('code') and _transfer_digest(m) else None)
        if m.get('code'):
            kind=(invocation or {}).get('kind','historical_code')
        else:kind='procedure'
        entry='run_case_skill' if invocation and invocation.get('status')!='case_example' else 'read_operation_method'
        # Published job scripts have no template digest. Use the same stage-local
        # index as tag lookup. The normal execution path still verifies the
        # exact script, receipt and all current inputs before running anything.
        item=records.get(name)
        position=None
        if item and item.get('superseded_only'):
            continue
        if item and not library_index.eligible(item):
            kind,entry='reference','read_operation_method'
        elif item and item.get('kind')=='script' and item.get('scope')=='general':
            origin=m.get('source_job') or {}
            if (item.get('job') and item['job']==origin.get('job')
                    and origin.get('stage') in (None, library_index.ROLE)
                    and origin.get('request_sha256') and origin.get('result_sha256')):
                # The same executed job can have a legacy name and a newer
                # owner-confirmed address. Collapse only the identical recipe,
                # source, and receipt; exact lookups keep both addresses.
                identity=(item.get('key'),item['job'],origin['request_sha256'],origin['result_sha256'])
                if item.get('key'):
                    priority=(not item.get('owner_confirmed'),library_index.slot_rank(item),
                              library_index.quality_rank(item))
                    if identity in equivalent:
                        position,previous=equivalent[identity]
                        if previous<=priority:continue
                    equivalent[identity]=(len(rows) if position is None else position,priority)
                if library_index.slot_rank(item)>1:
                    kind,entry='script (needs inputs)','read_operation_method'
                else:
                    kind='script (adapt)' if item.get('quality')=='adapt' else 'script'
                    entry='run_case_skill'
        row=dict(name=name,when=m.get('applicability','')[:160],kind=kind,entry=entry)
        if position is None:rows.append(row)
        else:rows[position]=row
    # Shared lookup still resolves all historical IDs. Compact only the directory.
    choices={};order=[]
    for page in rows:
        item=records.get(page['name'],{})
        if not library_index.eligible(item):continue
        key=(item.get('scope'),item.get('method_family') or item.get('key') or page['name'])
        weight=(not item.get('owner_confirmed'),library_index.slot_rank(item),library_index.quality_rank(item))
        if key not in choices:order.append(key)
        elif choices[key][0]<=weight:continue
        choices[key]=(weight,page)
    return library_index.expose_alternatives([choices[key][1]for key in order],records)


def workbench_python_catalog():
    """Compact directory of installed Python imports; optional and composable."""
    return [
        dict(module='agent_retarget.retarget.hand_model',
             functions='inventory, select_surface, material_jacobian',
             when='Named palm, finger, surface, joint and actuator geometry plus material Jacobian.',
             example='from agent_retarget.retarget.hand_model import inventory\nh=inventory(model,side)\n# h["actors"], h["wrist_coordinates"], h["palm_surfaces"]'),
        dict(module='agent_retarget.rua.library_physics',
             functions='measured_hinge, relative_peak, body_load, probe_station_reader, selected_parent, follow_gt',
             when='Track a named hinge or propagate a loaded grip with measured stations and relative GT.',
             example='from agent_retarget.rua.library_physics import probe_station_reader\nevents,station=probe_station_reader(probe,result_path,object_id=oid,side=side)\nk,point=station(contact_index)  # loaded event'),
        dict(module='agent_retarget.rua.probe_trace',
             functions='recorded_probe, recorded_draft, sim_frame, endpoint_pose, load_arrays, object_gt, state_samples, load_trace, pose_samples, contact_series, contacts_at, measure_support_windows, first_load_loss, surface_series, material_station_series, pose_errors, relative_errors, summed_wrench',
             when='Object GT, poses, loads, COM, materials and hand drives. After mj_step use pt.endpoint_pose(m,d) for end poses and d for solver loads.',
             example='from agent_retarget.rua import probe_trace as pt\np=pt.recorded_probe(result,object_id=oid)  # pt.recorded_draft(archive) for drafts only. Use pt.object_gt below for a replay.\nts,qpos,ctrl=p["time_s"],p["qpos"],p["ctrl"]\ng=p["gt"]["objects"][oid]  # *_body_xyz_wxyz for FK; *_xyz_wxyz for mesh\n# pt.contacts_at(p["model"], events_path, t_s, other_geom=pad) for measured pairs and normal N\n# pt.sim_frame(p["model"],p["poses"],-1,bodies=[p["body"]],hands=[side],trace=p["trace"])\n# pt.object_gt(model,poses,bindings,object_ids=[oid],relative_pairs=[(oid,other)],window=span)\n# a=pt.load_arrays(archive,"reference_source_time_s","qpos","qvel","ctrl")\n# pt.state_samples(a,nq=model.nq,times_s=times,source_clock=True)'),
        dict(module='agent_retarget.rua.joint_control',
             functions='hand_actuator_names, guide_grip, guide_relative_grip, gt_material_correction, point_jacobian_correction, solve, wrist_residual_translation, compose_anchor_edits',
             when='Held pairs: jc.guide_relative_grip(p,oid,receiver,side=side,window=span,gain=.1,rotation_gain=.2,max_move_m=.006,max_rotation_rad=.08,blend_s=.25). Axis receiver-local. Retain other hand.',
             example='from agent_retarget.rua import joint_control as jc\ndrives=jc.hand_actuator_names(model,side,digits=digits,include_wrist=use_wrist)\nr=jc.gt_material_correction(model,p["qpos"][k],parent_at(p["time_s"][k]),p["gt"]["objects"][oid],k,actuators=drives,stations=stations,fraction=.25)\n# hand_geom/local_m + object_local_m; target_world_m for point_jacobian_correction\n# jc.compose_anchor_edits([dict(target_time_s=p["time_s"][k],**r)],span,missing="retain",end="return")'),
        dict(module='agent_retarget.rua.humanlike_control',
             functions='original_hand_track, native_relation_track, guide_tracking_delta, fit_guide_material',
             when='Same-clock hand GT, guide and actual grasp. Through turns use measured opposing patches. A single peak does not establish opposition. Preserve other drives.',
             example='import numpy as np\nfrom agent_retarget.rua import humanlike_control as hc,native_workbench_edits as edits\n# hc.original_hand_track(motion,geometry,oid,side,times)\n# patches: hand_geom,hand_local_m,object_body_local_m\nwith np.load("/inputs/original_native_reference.npz") as guide:\n    fit=hc.fit_guide_material(model,guide,clock,parent_applied,side=side,roles=roles,object_body=body_id,anchor_qpos=q,anchor_time_s=t,patches=patches,window=span,release_blend=release)\nedits.write_applied_edits("/inputs","/result/control_edits.json",phase_ids,fit["commands"],clock,parent_applied=parent_applied)  # post-initial slice'),
        dict(module='agent_retarget.rua.operation_recipe',
             functions='source_wrench',
             when='Free-body GT acceleration minus measured environment. For joints use inspect_operation_load with actual axis and constraints.',
             example='from agent_retarget.rua.operation_recipe import source_wrench\nfrom agent_retarget.rua.probe_trace import recorded_probe\np=recorded_probe(result)  # primary probe, interior k\nm=p["model"]\nest=source_wrench(m,m.body(p["body"]).id,p["gt"]["objects"][p["object_id"]]["target_body_xyz_wxyz"],p["time_s"],k,p["rows"][k])\n# joint_control.solve(...,required_wrench_world=est["required_wrench_world"])'),
        dict(module='agent_retarget.rua.contact_diagnostics',
             functions='nearest_material_surface, residual_wrench',
             when='Surface or wrench hypothesis only. Verify real contact.',
             example='from agent_retarget.rua import contact_diagnostics as cd\nsurface=cd.nearest_material_surface(model,data,geom_id,world_point)\nbalance=cd.residual_wrench(points,normals,friction,center,required,caps)'),
        dict(module='agent_retarget.rua.native_initial_boundary',
             functions='reference_commands, load_compiled_state, equality_evidence',
             when='Exact parent drives, including qpos-only legacy references.',
             example='import numpy as np\nfrom agent_retarget.rua.native_initial_boundary import reference_commands\nwith np.load(reference_path) as reference:\n    u=reference_commands(model,reference,initial_path)  # keep first command'),
        dict(module='agent_retarget.rua.native_workbench_edits',
             functions='write_applied_edits, write_control_edits, write_waypoint_control_edits, canonical_control_targets',
             when='Export a bound artifact directly to probe or draft.',
             example='from agent_retarget.rua import joint_control as jc,native_workbench_edits as edits\nr=jc.guide_grip(p,oid,side=side,window=span,gain=.1,max_move_m=.006,blend_s=.25)\n# guide_relative_grip too. Optional drive-only probe on that parent: keep_probe=result (mounted result.json). p["ctrl"] is applied. To keep the earlier prefix, start span after p["trace"]["protected_control_prefix"]["through_s"]. Stage pose or wider edits first.\na=edits.write_applied_edits("/inputs","/result/control_edits.json",phase_ids,**r)\n# Raw reference_commands: edits.write_control_edits(inputs,output,phase_ids,u[1:],clock[1:],target_channel="command")'),
        dict(module='agent_retarget.rua.control_continuity',
             functions='audit, kinematic',
             when='Optional wrist, finger and drive boundary diagnostics.',
             example='from agent_retarget.rua import control_continuity as cc\nsteps=cc.audit(model,clock,commands[1:],commands[0],window_s=span)\n# cc.kinematic(model,trajectory,phases)  # joint evidence'),
    ]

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
