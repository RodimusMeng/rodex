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

def publish_case(root, *, task, walkthrough, summary, skills, origin):
    if root is None:raise ValueError('Project task experience library is unavailable')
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
        source_stage='reference.scene_completion',**{k:request[k]for k in ('declared_outputs','control_output','control_parent','timeout_s','scene_handle','scene_input_map','kinematic_candidate','installed_prelude_check','shared_code','reused_job')if k in request},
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
    all_rows=catalog(root);g=dict(guide)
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
    from .library_prelude_scope import card_scope
    return card_scope(decorate(result,row),row)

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
    from .library_policy import retired
    superseded=retired(data)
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
                'separate':('extract extracts extracted extracting extraction disconnect disconnects disconnecting detach detached detaching unplug unplugs unplugging removal withdraw withdraws withdrawing uncap uncaps uncapping uncover uncovers','拔出 分离 揭盖 取出'),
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
        def rank(z):
            score,ident,_=z
            # A correct same-task Prelude walkthrough is more relevant to scene
            # building than downstream control code. Similar dynamics remains readable.
            if route=='prelude' and data[ident].get('origin',{}).get('stage') in ('reference.scene_completion','reference.prelude'):
                score *= 1.2
            return -score,ident
        from .library_index import collapse
        return collapse(data,sorted(rows,key=rank),limit,route)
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
            k=(tag['facet'],tag['value']);counts[k]=counts.get(k,0)+1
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
        home=Path(root) if root is not None else root_path()
        if home is None:raise ValueError('Task experience library unavailable')
        try:
            item=describe_code(dict(record=_read_record(home/'codes'/(key+'.json'),'code')),root)
            from .library_prelude_scope import HISTORICAL_MATERIAL, MATERIAL_NOTE
            if name in HISTORICAL_MATERIAL:
                item['historical_scope']=MATERIAL_NOTE
            return item
        except (OSError,ValueError) as error:raise ValueError('Historical code record unavailable: '+str(error)) from error
    if name.startswith('task-find:'):
        from .library_index import narrow_lookup
        return narrow_lookup(search(name.removeprefix('task-find:').strip(),root=root,route=route,_explicit=True))
    if name.startswith(('task-case:','task-guide:')):
        data=catalog(root);row=data.get(name)
        if row is None:raise ValueError('Choose an exact task record ID from the task catalog')
        superseded={x for r in data.values() if r['kind']=='guide' for x in r['guide'].get('supersedes',[])}
        from .library_policy import WITHDRAWN
        if name in WITHDRAWN:
            return dict(record=row,status='historical_withdrawn_handoff',withdrawal_sha256=WITHDRAWN[name])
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
                lambda:_source_code(home,source,route)) if current else []
        from .library_prelude_scope import on_read
        return on_read(result,name,index,route)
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

def initial_shelf(context, route='operation', root=None, workbench=None, *, _results=None):
    op=context.get('source_operation') or {}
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
    try:inputs=getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else None
    except (OSError,ValueError,KeyError,TypeError):inputs={}
    exposed_methods=set()
    from .library_index import linked_code
    def short(items, executable=True):
        out=[]
        for x in items:
            row=dict(id=x['id'],title=x['title'],takeaway=x.get('takeaway'),first_action=x.get('first_action'),open=x['open'])
            if not executable:row['role']='Open on demand; not a direct executable recommendation'
            if x.get('task_group'):row['task_group']=x['task_group']
            names=x.get('preferred_methods') or x.get('skills') or []
            names=[n for n in names if isinstance(n,str) and (n.startswith('workbench:') or (route=='prelude' and n.startswith('prelude:')))]
            if route=='prelude':
                from .workbench_learning import promotion_methods
                from .library_jobs import exact
                available={n:pair for n in names if n.startswith('workbench:') and (pair:=exact(n))}
                names=[n for n in names if n.startswith('prelude:') or (n in available and available[n][1].get('source_job',{}).get('stage')=='reference.scene_completion')]
            if names and executable and route in ('operation','prelude'):
                if route=='prelude':
                    from .prelude_skill_library import basic_check_cards
                    basic=basic_check_cards(workbench)
                    cards=[]
                    for n in names[:3]:
                        if n in basic:
                            cards.append(dict(name=n,open=dict(tool='search_prelude_skills',arguments=dict(query=n.removeprefix('prelude:'))),invocation=basic[n].get('invocation'),check=basic[n]))
                        elif n.startswith('prelude:'):
                            cards.append(dict(name=n,open=dict(tool='search_prelude_skills',arguments=dict(query=n.removeprefix('prelude:')))))
                        else:
                            c=_method_card(n,workbench,inputs=inputs)
                            c['open']=dict(tool='read_prelude_skill',arguments=dict(path='workbench/'+n.removeprefix('workbench:')+'/SKILL.md'))
                            cards.append(c)
                else:cards=[_method_card(n,workbench,inputs=inputs) for n in names[:3]]
                selected=next((c for c in cards if c.get('invocation')),cards[0])
                row['preferred_method']=selected['name']
                if selected['name'] in exposed_methods:
                    row['method']={'name':selected['name'],'open':selected['open'],'invocation_already_shown':True}
                else:
                    row['method']=selected;exposed_methods.add(selected['name'])
                if len(cards)>1:row['alternative_methods']=[c['open'] for c in cards if c is not selected]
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
        use=('Use a short intake period to inspect the source task and actively find qualified assets, prior building experience, and executable functional checks. Reuse or adapt suitable methods, then launch needed work promptly. A different task may share physical geometry or assembly. No forced lookup count, no extra review.' if route=='prelude' else 'First inspect the directly matching actionable experience/Guide and available executable method; reuse or adapt its decisive control when appropriate. Archives are evidence, not a fast solution. For different tasks use the listed physical analogies; do not force an unrelated method. No extra required lookup or review.'))
    # Share the existing typed search projection with an explicit physics question.
    # No extra catalog walk, observation, or implicit choice of a scene.
    focus=context.get('method_focus') or context.get('task')
    if (route=='prelude' and isinstance(focus,str) and 0<len(focus)<1100 and
            not results.get('matched_method_title') and getattr(workbench,'scene_inputs',None) is not None
            and context.get('stage') in (None,'reference.scene_completion')):
        from .prelude_skill_library import _scene_choices
        advertised=getattr(workbench,'tool_names',None)
        names=set(advertised() or ()) if callable(advertised) else set()
        if 'run_case_skill' in names:
            selected=_scene_choices(focus,shelf)
            if 'source_view'in shelf and 'inspect_calibrated_views'not in names:
                shelf.pop('source_view')
            if selected:
                row=shelf['methods'][0]=dict(shelf['methods'][0])
                from .library_policy import fill_current
                fill_current(row,context,inputs)
                shelf['methods']=shelf['methods'][:2]
    shelf=compact_shelf(shelf)
    if route=='prelude' and any(m.get('tool')=='run_case_skill' and m.get('scene_handle')
            and m.get('select')==[] and not m.get('arguments') for m in shelf.get('methods',())):
        shelf['use']=('Inspect task, assets and prior checks. Reuse or adapt an applicable bound scene method m directly with '
                      'run_case_skill(name=m["name"],scene_handle=m["scene_handle"],request=m.get("request",{}),reason=purpose,wait_s=30). '
                      'Other tasks can share geometry. No required lookup or extra review.')
    return shelf

def phase_shelf(context, phase_id, workbench=None, root=None):
    op=context.get('source_operation') or {}
    phase=next((x for x in op.get('phases',[]) if x.get('id')==phase_id),None)
    if not phase:return {}
    goal=phase.get('object_goal') or {}
    query=' '.join(x for x in (phase_id,phase['label'],_statement(goal.get('change'))) if x)
    # Preserve the owner's explicit selection and role scope on a node change.
    # Never infer a new selection from a camera, a trial or a parent seed.
    selected={k:context[k] for k in ('input_mode','kinematic_input_mode','stage','embodiment','current') if k in context}
    shelf=initial_shelf(dict(task=query,source_id=context.get('source_id'),task_experience=context.get('task_experience',{}),**selected),root=root,workbench=workbench)
    if not shelf.get('methods') and not shelf.get('similar_cases') and not shelf.get('active_guides'):return {}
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
