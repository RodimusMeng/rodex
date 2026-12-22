"""Stage-independent label spelling and exact family selection. No control decisions."""
import hashlib
import json
import re
import unicodedata
from functools import lru_cache

VERSION='oakink-library/v2'
NAMES={'task':'action semantic operation 任务 动作',
       'operation-direction':'direction task-direction 操作方向 方向',
       'primary-object':'primary main-object target-object 主操作物 主对象',
       'secondary-object':'counterpart secondary receiver secondary-object/receiver functional-counterpart 相关物 接收物 功能对件 次要对象',
       'support':'support-object 支撑 承托','tool':'instrument 工具','object':'物体 物品',
       'material-shape':'shape 材料形状','functional-relation':'mechanism physical-mechanism relation 功能关系 机构',
       'contact':'手物关系 接触','geometry':'几何困难 几何','failure':'failure-mode 失效模式 失败',
       'technique':'control-strategy control 控制方法 技法','method-type':'方法类型',
       'embodiment':'hand-model 手型','input-mode':'输入模式','phase':'阶段','stage':'管线阶段'}
ALIASES={a:f for f,n in NAMES.items() for a in [f,*n.split()]}
VALUES={
 'insert':('insertion','插入','插接'),'extract':('remove-from','pull-out','withdraw-from','拔出','取出'),
 'open':('opening','打开'),'close':('closing','关闭'),'unscrew':('screw-off','拧开','旋开'),
 'tighten':('screw-on','拧紧'),'press':('按下','按压'),'release':('释放',),
 'lift':('lift-up','抬起'),'transfer':('搬运','移送'),'place':('放置',),
 'usb-stick':('u盘','usb-flash-drive','usb-drive','usb-memory-stick'),
 'usb-hub':('usb集线器','usb-集线器'),'bottle-cap':('瓶盖','bottle-lid'),
 'bottle':('瓶子',),'sponge':('海绵',),'beaker':('烧杯',),'test-tube':('试管',),
 'desk-lamp':('台灯',),'clearance':('净空',),'support':('承托',),'slip':('滑移',),
 'loss-of-support':('失托',),'opposition':('对捏',),'pinch':('指夹',),
 'penetration':('穿入','穿透'),'dynamics':('动力学','reference.native-operation'),
 'kinematics':('运动学','kinematic','reference.kinematics'),
 'prelude':('场景建模','reference.scene-completion'),'strong':('强输入',),'weak':('弱输入',)}
VALUE_KEYS={k:f for f,v in VALUES.items()for k in (f,*v)}
@lru_cache(maxsize=8192)
def slug(v):
    return re.sub(r'[\s_‐‑–—-]+','-',unicodedata.normalize('NFKC',v).strip().casefold()).strip('-')
def facet(v):return ALIASES.get(slug(v),slug(v))
def label(v):return VALUE_KEYS.get(slug(v),slug(v))
STAGES={'reference.scene_completion':'prelude','reference.native_operation':'dynamics','reference.kinematics':'kinematics'}
# These are task identity. Contact, technique and failure are searchable, not a family key.
CORE=('task','operation-direction','primary-object')
SCOPE=CORE+('secondary-object','support','tool','functional-relation','material-shape','geometry','embodiment','input-mode')
def both_hands_action(k,v):
    return (facet(k)=='operation-element' or k in ('动作','操作','基础动作','原子操作','primitive-action')) and v in ('双手回撤','双手撤离','双手撤手','两手撤离','双腕回撤')

def normalize(tags,stage=None,mode=None):
    data={}
    for t in tags:
        raw,value=slug(t['facet']),slug(t['value'])
        k,value=language.typed(facet(raw),value)
        if both_hands_action(raw,slug(t['value'])):
            k,value='operation-element','withdraw'
            data['hand-coordination','bilateral']=tag('hand-coordination','bilateral')
        elif raw in ('动作','操作','基础动作','原子操作','primitive-action')and value in SPELLING['operation-element']:
            k='operation-element'
        v=term(k,value)
        if not k or not v:continue
        if stage and k=='stage' and v!=STAGES.get(stage,stage):raise ValueError('stage belongs to the signed role')
        if mode and k=='input-mode' and v!=label(mode):raise ValueError('input-mode conflicts with the signed source')
        row=data.setdefault((k,v),dict(facet=k,value=v))
        alt=[*row.get('aliases',[]),*t.get('aliases',[]),t['value'],*VALUES.get(v,())]
        alt=list(dict.fromkeys(a.strip() for a in alt if a.strip() and a.strip()!=v))
        if alt:row['aliases']=alt[:8]
    if stage:
        v=STAGES.get(stage,stage)
        data[('stage',v)]=dict(facet='stage',value=v)
    if mode:data[('input-mode',label(mode))]=dict(facet='input-mode',value=label(mode))
    return list(data.values())

# Public tag interface. Keep case and guide tag arrays <=24, including normalization.
MANDATORY=('operation-element','object-type','object-name')
MAX_TAGS=24
NAMES.update({
    'operation-element':'element atomic-action action-primitive action-element manipulation operation-primitive primitive atom 操作元素 操作要素 操作原语 原子动作 动作原子 动作元素 基本动作',
    'object-type':'object-class object-category shape-class 物体类型 物体类别 形状类型',
    'object-name':'item item-name specific-object concrete-object 具体物件 具体物体 物件 物品名',
    'grasp':'grip grasp-type grasp-mode hand-use finger-group 手型使用 手指群 握持 握持方式',
    'wrist':'wrist-action wrist-motion wrist-strategy 手腕 手腕特殊处理 腕部 腕部动作',
})
NAMES['functional-relation']+=' functional-pair'
NAMES['secondary-object']+=' receiving-object'
NAMES['tool']+=' tool-object'
ALIASES.update({a:f for f,n in NAMES.items() for a in [f,*n.split()]})
from .library_vocabulary import SOURCE,TYPES,ITEMS,PRIMITIVES,SPELLING
from . import library_language as language
language.extend(SPELLING,slug)
ASSET_NAMES={slug(key):val for key,val in ITEMS.items()}
ALIASES.update({alias:key for key,group in language.DIMENSIONS.items()for alias in (key,*group)})
OBJECT_ROLES=('primary-object','secondary-object','receiver','tool','support','object')
INVALID={'','none','unknown','other','n/a','any','generic','object','unspecified','物体','未知','其他','na','null','-'}
USAGE=('Search task-tag:<facet>:<value>|<facet>:<value> (AND) or task-tags:<facet>. '
       'Same canonical tags for all stages. 3–7 useful dimensions, up to 24 tags, multiple values per dimension. '
       'Required dimensions: operation-element, object-type, object-name. Known source tags are prefilled. '
       'Distinct facets: hand-coordination, wrist, failure and technique. Chinese and English aliases resolve automatically. '
       'Add precise hand/contact, wrist or mechanism details only when observed. Separate roles and directions. '
       'Add layer:case, layer:guide, layer:general or layer:case-method as needed. '
       'Search work-kind (e.g. compute), subject (e.g. torque), operation-element or task-class. '
       'See task-tags:standard for examples.')
CONFIRM=('In the program that returns your chosen result, call record_case_retrospective once and still return that result. Publication follows acceptance. '
         'Prefer confirmed_use alone: {job, title, when, use, observed, limit, tags}. Give the successful Job, '
         'the concrete problem, how to reuse or adapt it with current inputs, the result you actually checked '
         'and a limit or counterexample. For a procedure without code replace job with tool naming a retained success. '
         'Case, tested Skill/Code, walkthrough and Guide are published from that one attestation. '
         'Use scope=case for a case-only method. Optional method_tags and steps=[{job or tool, scope, tags, use}] for other tested steps. '
         'Set scope=general on any reusable steps. When amending, supply just the correction. ')
def spec():
    return dict(version=VERSION,max_tags=MAX_TAGS,dimensions='Typically 3–7. Several values per dimension can coexist.',
             required=list(MANDATORY),
             role_fields=['operation-direction','primary-object','secondary-object','support','tool'],
             canonical_facets=sorted(set(NAMES)|set(language.DIMENSIONS)|{'task-class'}),
             layer_filters={'case':'experience','guide':'guide linked to the same group','general':'reusable Skill/Code','case-method':'single task step','method':'steps across both scopes'},
             names='Use task-tags:<facet> for active values. Chinese and English equivalents are indexed without duplicate labels.',
             rules=['Use lowercase singular kebab-case. English and Chinese aliases are equivalent within their own dimension.',
                    'Separate object-name from object-type, item roles and task direction. Preserve compound tasks.',
                    'Name the actual hand strategy and wrist motion only if evidenced. A twist does not imply a wrist strategy.',
                    'Same exact family gets a new active guide and case. Other tasks stay separate. Older IDs remain readable.'],
             examples={'work-kind':['inspect','measure','analyze','compute','compare','fit','build','adjust'],
                       'subject':['clearance','support','object-gt','hand-gt','wrist','torque','contact-load'],
                       'operation-element':['fine-finger','finger-grasp','whole-palm-grasp','simple-finger','twist','pinch','pour'],
                       'object-type':['cup','mug','slender','rod','large-cylinder','cap','large-lid','small-flat','thin-sheet','screw-cap'],
                       'object-name':['toothbrush','chopsticks','usb-stick','bottle-cap'],
                       'grasp':['tripod-pinch','opposition','regrasp'],'wrist':['pronation','supination','avoidance','roll'],
                       'optional':['primary-object','secondary-object','operation-direction','functional-relation','contact','technique','failure']},
             query='task-tag:operation-element:twist|object-name:bottle-cap. Combine exact filters with |. Use task-tags:<facet> to see actual values.')
@lru_cache(maxsize=32768)
def term(k,v):
    val=slug(v)
    if k in OBJECT_ROLES+('object-name',):
        return ASSET_NAMES.get(val, SPELLING['object-name'].get(val,label(v)))
    if k in ('operation-element','operation-direction'):
        return SPELLING['operation-element'].get(val,PRIMITIVES.get(val.replace('-','_'),label(v)))
    if k in SPELLING:return SPELLING[k].get(val,val)
    return label(v)
def tag(k,v):return dict(facet=k,value=term(k,v))
def uid_of(origin):
    raw=str(origin.get('source_id')or'')
    ids=[s for s in re.findall(r'(?<![0-9a-f])[0-9a-f]{20}(?![0-9a-f])',raw)if s in SOURCE]
    if raw in SOURCE:return raw
    if re.fullmatch('[0-9a-f]{8,19}',raw):
        # Read historical abbreviated display IDs only for label lookup.
        # Never use them as owner identity or to bind a Job or supersede a case.
        same=[k for k in SOURCE if k.startswith(raw)]
        if len(same)==1:return same[0]
    if not ids:
        ids=[s for s in re.findall(r'(?<![0-9a-f])[0-9a-f]{20}(?![0-9a-f])',str(origin.get('owner_session','')))if s in SOURCE]
    if len(set(ids))==1:return ids[0]
def presets(origin):
    uid=uid_of(origin)
    if uid is None or origin.get('input_mode')=='weak':return {}
    ops,items,types,key=SOURCE[uid]
    return dict(zip(MANDATORY,(ops,types,items)))
def known(tags,origin):
    """Prefer explicit semantic roles. Seed from immutable annotations, never infer a hand strategy from the object."""
    hints=presets(origin)
    if hints:
        # Source inventory is stronger evidence for names than generic role words.
        for i in range(max(map(len,hints.values()))):
            for k in MANDATORY:
                if i<len(hints[k]):yield tag(k,hints[k][i])
        return
    for t in tags:
        if t['facet']in OBJECT_ROLES:
            name=term('object-name',t['value'])
            if name in TYPES:
                yield tag('object-name',name)
                for k in TYPES[name]:yield tag('object-type',k)
        elif t['facet']in ('operation-direction','task','grasp','contact'):
            k=term('operation-element',t['value'])
            if k in SPELLING['operation-element'].values():yield tag('operation-element',k)
def brief(origin):
    hints=presets(origin)
    if not hints:return 'Provide the 3 required facets from evidence in this role.'
    return 'Prebound source tags (tracked items, not roles) '+json.dumps(hints,ensure_ascii=False,separators=(',',':'))+'. Add only useful details, including the demonstrated strategy. Do not retype these.'
def scoped(tags,origin,*,legacy=False,notes=''):
    # The limit applies both to the original request and to the visible index.
    # Mandatory facts filled from the signed source do not consume authoring slots twice.
    if not legacy and len(tags)>MAX_TAGS:raise ValueError('Submit at most 24 labels. Use aliases for synonyms.')
    base=normalize(tags)
    hints=presets(origin)
    foreign=set()
    if hints:
        # A different *known* asset is only additional when the owner actually mentions
        # it. Untagged scene additions such as a sheet need not be in the tracking list.
        for t in base:
            v=t['value']
            if t['facet']=='object-name' and v in TYPES and v not in hints['object-name']:
                aliases={s for s,k in SPELLING['object-name'].items()if k==v} if notes else ()
                if not any(re.search(r'(?<![a-z0-9])'+re.escape(s)+r'(?![a-z0-9])',slug(notes)) for s in aliases):
                    foreign.add(v)
    def valid(t):
        k=t['facet'];v=t['value']
        if v in INVALID:return False
        if k=='object-name' and v in foreign:return False
        if k=='object-type' and foreign and v not in hints[k] and any(v in TYPES[n]for n in foreign):return False
        return True
    supplied=[t for t in base if valid(t)]
    # Capture explicit language only. A technique such as a command lead does not
    # imply a measured lead. Do not treat hypothetical counterexamples as symptoms.
    extra=declared(tags,notes)
    auto=list(known(supplied,origin))
    if hints:
        focus={term('object-name',t['value']) for t in supplied if t['facet']in OBJECT_ROLES}
        focus.update(n for n in hints['object-name'] if n in slug(notes))
        auto.sort(key=lambda t:0 if t['value'] in focus or (t['facet']=='object-type' and any(t['value']in TYPES.get(n,())for n in focus))else 1)
    have={t['facet']for t in supplied}
    must=[]
    for k in MANDATORY:
        if k in have:continue
        fill=next((t for t in auto if t['facet']==k),None)
        if fill:must.append(fill)
        elif not legacy:raise ValueError('Give an evidenced '+k+' tag for this task. See task-tags:standard.')
    pool=must+supplied
    if len(pool)>MAX_TAGS:
        # Keep one value per dimension first. The owner request and unindexed labels
        # remain attached to the exact retained receipt.
        keep=[];seen=set()
        for t in pool:
            if t['facet']not in seen:
                seen.add(t['facet']);keep.append(t)
        pool=keep+[t for t in pool if t not in keep]
    result=[];keys=set()
    for t in pool+extra+auto:
        if len(result)>=MAX_TAGS:break
        sig=(t['facet'],t['value'])
        if sig not in keys:result.append(t);keys.add(sig)
    return result
def family(tags,origin):
    """Family membership comes from the actual task, not a similarity score or a solution choice."""
    by={}
    for t in tags:
        k=facet(t['facet'])
        if k in SCOPE+MANDATORY:by.setdefault(k,set()).add(term(k,t['value']))
    for k in MANDATORY:
        if not by.get(k) or by[k]&INVALID:raise ValueError('Add a precise '+k+' to this task.')
    uid=uid_of(origin)
    scope={'stage':origin['stage']}
    if uid and origin.get('source_id')==uid and origin.get('input_mode')!='weak':
        # Exact canonical source instruction, primitive set and object roles/counts.
        # Case-level labels such as wrist roll, failed contact or solver are not identity.
        scope['source_task']=SOURCE[uid][3]
    else:
        needed=[k for k in CORE if not by.get(k)or by[k]&INVALID]
        if needed:raise ValueError('An unindexed task needs a precise '+', '.join(needed)+'.')
        for k in SCOPE+MANDATORY:
            if k in by:scope[k]=sorted(by[k])
    for k in ('input-mode','embodiment'):
        val=origin.get(k.replace('-','_'))
        if val:scope[k]=[term(k,str(val))]
    raw=json.dumps(scope,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest(),scope
# Only immutable Guide IDs with verified links. Intersection of core tags of
# directly supported cases, excluding counterexamples and method analogies.
_LEGACY_CORE = {}
_labels={}
def evidence(row):
    key=row.get('id')
    if key and key in _labels:return _labels[key]
    body=row.get('task')or row.get('guide')or{}
    origin=row.get('origin')or{}
    supplied=body.get('tags',[])
    if row.get('kind')=='guide' and key in _LEGACY_CORE and not origin.get('family_tx'):
        supplied=[*_LEGACY_CORE[key],*supplied]
    labels=scoped(supplied,origin,legacy=True,notes=body.get('title','')+'\n'+body.get('scenario',''))
    if key:
        if len(_labels)>=4096:_labels.clear()
        _labels[key]=labels
    return labels


def retired(data):
    archive={k for r in data.values() if r['kind']=='guide'for k in r['guide'].get('supersedes',())}
    archive.update(r['origin'].get('supersedes_case') for r in data.values() if r['kind']=='case')
    archive.update(k for k,r in data.items()if r.get('origin',{}).get('archive_only'))
    return archive
def source_search_keys(row):
    """Search by verified task inventory, independent of display budget. No claim of a particular method or measurement."""
    o=row.get('origin') or {}
    if (row.get('kind')!='case' or o.get('stage')!=ROLE
        or (o.get('source_id') is not None and o['source_id'] not in SOURCE)
        or o.get('input_mode')=='weak' or o.get('evidence_grade')in (*BAD,'historical_source_only')):return set()
    return {(k,term(k,v)) for k,values in presets(o).items()for v in values}

def _fast_tags(rows,*,history=False):
    # One small index per active content-addressed snapshot. No script scans.
    # Record IDs change with their full content or scope. Transactions are
    # filtered by visible() before looking up a snapshot.
    global _index
    identity=(tuple(rows),history)
    if _index is not None and identity==_index[0]:return _index[1]
    counts={};terms={};rankings={}
    gone=() if history else retired(rows)
    for ident,row in rows.items():
        if ident in gone:continue
        o=row.get('origin') or {}
        grade=o.get('evidence_grade')
        neg=grade in BAD or grade=='historical_source_only'
        executable=bool((o.get('reuse_entry')or{}).get('tool')=='run_case_skill')
        if neg:rank=8
        elif o.get('stage') and o['stage']!=ROLE:rank=7
        elif row['kind']=='guide':rank=0 if executable else 2
        elif executable:rank=1
        elif o.get('task_code_ids'):rank=3
        else:rank=4
        rankings[ident]=rank
        prim=set();alias=owner_contact_keys(row)|source_search_keys(row)
        if o.get('input_mode'):alias.add(('input-mode',label(o['input_mode'])))
        for tag in evidence(row):
            k=facet(tag['facet']);key=(k,term(k,tag['value']))
            prim.add(key)
            for value in tag.get('aliases',[]):
                key=(k,term(k,value))
                if k in ('operation-direction','operation-element') and key[1]in DIRECTIONS and key[1]!=term(k,tag['value']):continue
                if k in language.DISTINCT and language.OPPOSITE.get(key)==(k,term(k,tag['value'])):continue
                if k=='object-name' and key[1]in TYPES and key[1]!=term(k,tag['value']):continue
                alias.add(key)
        from .library_vocabulary import TASK_NAMES
        from .library_terms import PARENTS
        uid=uid_of(o)
        if uid and o.get('input_mode')!='weak':alias.add(('task-class',slug(TASK_NAMES[uid])))
        for parent,children in PARENTS.items():
            if any(('operation-element',v)in prim for v in children):alias.add(('operation-element',parent))
        # An assembly alias is searchable only with its component set. Do not
        # synthesize an object or conflate part roles for the simulation.
        for asset,parts in language.ASSEMBLIES.items():
            if all(('object-name',part) in prim for part in parts):alias.add(('object-name',asset))
        if prim&{('object-name','usb-stick'),('object-name','usb-hub')}:alias.add(('object-type','usb'))
        for k,v in prim.copy():
            if k=='operation-direction'and v in DIRECTIONS:alias.add(('operation-element',v))
        for k in prim:counts[k]=counts.get(k,0)+1
        for k in prim|alias:terms.setdefault(k,set()).add(ident)
    index=(counts,terms,rankings)
    _index=(identity,index)
    return index

_index=None
BAD=('counterexample','low_quality_counterexample','original_functional_closeout_with_quality_residuals_not_exemplar')
def job_offer(spec):
    """Preserve one measurement's exact input roles on both current and archived offers."""
    from . import library_jobs as jobs
    entry=jobs.offer(spec,brief=True)
    if ROLE=='reference.native_operation' and 'probe' in entry.get('arguments',{}):
        # offer has already resolved this request. Do not re-open source jobs.
        entry['binding']['bind_probe']=sorted({a[6] for h,meta in spec['request']['inputs'].items()
            if not meta.get('contact_archive_member') and (a:=jobs.ADDRESSED.fullmatch(h)) and a[4]})
    return entry

def offer_archived(card,row,root):
    """Resolve only the displayed historical entries, and only against original digests."""
    if card.get('reuse_entry') or card.get('counterexample'):return
    o=row.get('origin',{})
    if o.get('stage')!=ROLE or o.get('evidence_grade') in BAD or o.get('evidence_grade')=='historical_source_only':return
    if o.get('family_tx')or not o.get('task_code_ids') or not o.get('owner_session'):return
    from . import library_jobs as jobs
    from .library_index import unique_names,projection
    for ref in unique_names(o['task_code_ids'],projection(root))[:2]:
        try:
            spec=jobs.load_code(ref,root)
            if spec.get('legacy_scope') or spec.get('stage')not in (None,ROLE):continue
            if spec['request']['source_id']not in (o.get('owner_session'),o.get('source_id')):continue
            card['reuse_entry']=job_offer(spec)
        except (OSError,KeyError,ValueError,TypeError,jobs.ToolFeedbackError):continue
        card['tested_uid']=uid_of(o)
        card['when']=str(spec['request'].get('reason')or row['task'].get('scenario')or'')[:250]
        card['limit']='Historical successful program. Check task-specific assumptions. No transfer claim.'
        card['verified_origin']='archived_job'
        for key in ('embodiment','input_mode'):
            if o.get(key):card[key]=o[key]
        break

def tag_lookup(rows,name,card,route,start=1,root=None):
    if name=='task-tags:standard':return spec()
    if type(start)is not int or start<1:raise ValueError('Use a positive page start.')
    counts,terms,rankings=_fast_tags(rows)
    if not name.startswith('task-tag:'):
        key=facet(name.partition(':')[2])
        from .library_index import view
        method_terms=view(rows,root).by_tag
        present={p for p in set(terms)|set(method_terms) if p[0] not in ('case','group','method-group') and (not key or p[0]==key)}
        idx=view(rows,root)
        tags=[dict(facet=k,value=v,records=len({idx.by_group.get(i,i)for i in terms.get((k,v),())}),
              methods=sum(1 for _ in idx.distinct(method_terms.get((k,v),()))))for k,v in sorted(present)]
        tags.sort(key=lambda t:-(t['records']+t['methods']))
        if not key:return dict(tags=tags)
        return dict(facet=key,tags=tags[start-1:start+19],total=len(tags),next_start=start+20 if start+19<len(tags)else None)
    from .library_index import search
    return search(rows,name.partition(':')[2],card,route,start,root)

def decorate(card,row):
    # Small task-level shortcut; keep the original method list available.
    o=row.get('origin') or {}
    card['tags']=evidence(row)
    if o.get('stage'):card['stage']=o['stage']
    if o.get('family_key'):card['family_key']=o['family_key']
    if not o.get('reuse_entry') and o.get('task_code_ids') and o.get('evidence_grade') not in ('counterexample','low_quality_counterexample','original_functional_closeout_with_quality_residuals_not_exemplar'):
        ref=o['task_code_ids'][0]
        card['retained_code']={'code_files':[ref],'open':{'tool':'read_prelude_skill','arguments':{'path':ref.replace(':','/',1)}} if card['open']['tool']=='read_prelude_skill' else {'tool':'read_operation_method','arguments':{'name':ref}}}
    if o.get('reuse_entry'):
        t=row.get('task') or row.get('guide') or {}
        card['reuse_entry']=o['reuse_entry']
        card['when']=str(t.get('scenario') or '')[:320]
        att=o.get('confirmed_use') or {}
        card['limit']=str(att.get('limit') or t.get('limits') or '')[:180]
        if o.get('input_mode'):card['input_mode']=o['input_mode']
        if o.get('source_id'):card['tested_uid']=o['source_id']
        if o.get('embodiment'):card['embodiment']=o['embodiment']
    return card


DIRECTIONS={'insert','extract','open','close','unscrew','tighten','press','release','lift','transfer','place','turn','push','pull'}
def visible(data,home=None):
    # Hide interrupted half-publications. Old immutable records stay addressable.
    cases={};guides={}
    for key,r in data.items():
        unit=r.get('origin',{}).get('family_tx')
        if not unit:continue
        if r['kind']=='case':cases[unit]=key
        else:guides.setdefault(unit,[]).append(key)
    both={k for k,v in cases.items() if any(v in data[gid]['guide']['case_ids']for gid in guides.get(k,()))}
    if both and home is not None:
        # Only a committed case-guide pair can replace its predecessor.
        folder=home/'.owners'
        committed={p.stem for p in folder.glob('*.json')}
        both.intersection_update(committed)
    return {key:r for key,r in data.items()if not (tx:=r.get('origin',{}).get('family_tx'))or tx in both}


ROLE='reference.native_operation'
QUERY_READER='read_prelude_skill' if ROLE=='reference.scene_completion' else 'read_operation_method'
ARG_NAME='path' if ROLE=='reference.scene_completion' else 'name'
GOAL_ARG={'reference.scene_completion':'scene_handle=scene_handle',
          'reference.kinematics':'request={"candidate_id":candidate_id}',
          'reference.native_operation':'control_reference=preflight_id, phase_id=phase_id'}[ROLE]
READER_NOTE=(' task-tag:<facet>:<value> supports | for AND. The result is a dict. '
             'methods contains stage-tested choices. Match by when, outputs and limit as well as title. select names the current inputs. '
             'task-find:<phrase> handles Chinese, English and aliases. Use matched_tags, when, outputs and limit regardless of title wording. related lists partial matches with gaps. '
             'Layer filters: case, guide, general, case-method. Use task-tag:case:<case id> for its steps. '
             'Run methods by tool, import python snippets, open procedures. '
             'Use task-tags:standard for the shared spelling. Empty methods means no linked code in this page.')
JOB_OUTPUT=' Completed Job text: job["output_tail"] (last 10000 bytes). Sealed files: job["artifact_sha256"].'
LAUNCH_NOTE=(' Use the selected method card directly. For a bound probe method in context["node_methods"]["methods"], '
             'm=context["node_methods"]["methods"][i]. Edit your current choices in a=dict(m["arguments"]) and call '
             'run_case_skill(**dict(a,name=m["name"],reason=purpose,wait_s=30)). Keep the selected probe. Use ID variables. '
             'For a control script select control_reference=preflight_id, phase_id=phase_id as requested. Use request.inputs={"0":{"job":current_job}} for the first listed slot. '
             'To adapt code use request.edits=[{"old":...,"new":...}] on a unique source span, or mount code_files=[name].')
def lookup_note():
    return READER_NOTE+' hit='+QUERY_READER+'('+ARG_NAME+'="'+('task-tag/' if ROLE=='reference.scene_completion'else'task-tag:')+'object-name:<item>"). In hit["methods"] use name and select.'
def methods(matches):
    out=[];seen=set()
    for hit in matches:
        ref=hit.get('reuse_entry') or {}
        args=ref.get('arguments')or{}
        name=args.get('name')
        if not name or name in seen or hit.get('counterexample')or ref.get('tool')!='run_case_skill':continue
        if hit.get('stage') and hit['stage']!=ROLE:continue
        row=dict(name=name,title=hit['title'],outputs=ref.get('outputs',[]))
        if name.startswith('task-code:') and hit.get('family_key') and hit.get('id'):
            row['source_case']=(hit.get('task_group') or {}).get('experience') or hit['id']
        # offer_archived has already resolved the exact stage and verified
        # the archived job. Do not lose its executable address in the short
        # guide, particularly when compact_shelf removes a duplicate link.
        if hit.get('verified_origin')=='archived_job' and re.fullmatch('task-code:[a-f0-9]{24}',name):
            row.update(tool=ref['tool'],kind='script',code_files=[name])
        row['select']=[k for k in args if k not in ('name','reason','request','wait_s')]
        if args.get('request'):row['select'].extend('request.'+k for k in args['request'])
        row.update(when=hit.get('when',''),limit=hit.get('limit',''))
        row['tags']=[t['value']for t in hit.get('tags',[])if t.get('facet') in MANDATORY+('wrist','grasp','hand-coordination','contact','technique','failure')][:24]
        for k in ('stage','input_mode','embodiment','tested_uid','verified_origin'):
            if hit.get(k):row[k]=hit[k]
        if args.get('request') and set(args['request'])-{'candidate_id'}:row['request']=args['request']
        if args.get('probe'):row['probe']=args['probe']
        for field in ('slots','slot_to_argv','input_example'):
            if ref.get(field):row[field]=ref[field]
        if ref.get('binding'):row.update(ref['binding'])
        seen.add(name);out.append(row)
    return out


_PROBE_TRACE={'measure_support_windows','first_load_loss','summed_wrench','support_series'}
_PROBE_CONTACT={'contacts_at','contact_series','probe_station_reader'}
_PROBE_RECORD={'recorded_probe','object_gt','pose_errors','sim_frame','source_wrench',
               'material_station_series','surface_series','guide_grip','gt_material_correction','follow_gt'}

def _probe_roles(m):
    """Only one explicitly declared group. Preserve all choices for comparisons."""
    if m.get('kind')=='python':
        fn=m['name'].rsplit('.',1)[-1]
        if fn in _PROBE_TRACE:return {'result.json'}
        if fn in _PROBE_RECORD|_PROBE_CONTACT:
            return {'result.json','poses.npz','model.mjb','BINDINGS.json'}|(
                    {'contact_events.npz'} if fn in _PROBE_CONTACT else set())
    if m.get('tool')=='run_case_skill' and 'probe' in m.get('select',()):
        roles=set(m.get('bind_probe') or ())
        if roles & {'result.json','poses.npz','contact_events.npz'}:return roles
    return set()


def _support_values(probe,name,args):
    """Reuse only the exact editable measurement already returned by this probe."""
    call=(probe.get('probe_actions') or {}).get('batch_support')or{}
    if not isinstance(call,dict) or call.get('tool')!='run_case_skill':return None
    measured=call.get('arguments')
    if not isinstance(measured,dict) or measured.get('name')!=name:return None
    if args.get('role_values')!={'queries_json':'<JSON array of chosen object_id and window_s>'}:return None
    oid=probe.get('object_id')
    span=probe.get('window_s')
    if (not isinstance(oid,str) or not oid or not isinstance(span,(tuple,list)) or len(span)!=2
            or not all(type(x) in (float,int) for x in span) or not -float('inf')<span[0]<=span[1]<float('inf')):return None
    if (measured.get('probe')==args.get('probe')=={k:probe[k]for k in ('preflight_id','probe_id')}
            and measured.get('role_values')=={'queries_json':[dict(object_id=oid,window_s=span)]}):
        return dict(queries_json=[dict(object_id=oid,window_s=list(span))])


def _bind_probe_card(m,probe):
    """Fill the single observation slot shown by this template or retained job."""
    required=_probe_roles(m)
    if not required or not required<=probe['workbench_inputs'].keys():return False
    if m.get('kind')=='python':return True
    args=m.get('arguments')or{}
    for source in (m,args):
        req=source.get('request') or {}
        if req.get('probe') or req.get('probes') or source.get('input_overrides'):return False
        if source.get('probe') not in (None,dict(preflight_id='<trial parent>',probe_id='<trial>'),
                                      dict(preflight_id='<selected probe parent>',probe_id='<selected probe>')):return False
    ref={k:probe[k] for k in ('preflight_id','probe_id')}
    if 'probe'in args:m['arguments']=dict(args,probe=ref)
    else:m['probe']=ref
    m['select']=[k for k in m['select'] if k!='probe']
    if 'probe'in args and (values:=_support_values(probe,m['name'],m['arguments'])):
        m['arguments']['role_values']=values
        m['select']=[k for k in m['select'] if k!='role_values']
        m['usage']='Recorded target and window from the selected receipt. Edit queries_json for other covered windows.'
    need=[x for x in m.get('needs_current_evidence',()) if x!='probe']
    if need:m['needs_current_evidence']=need
    else:m.pop('needs_current_evidence',None)
    return True


def _probe_scope(probe,context):
    """Keep a selected measurement inside its phase and any explicit window."""
    if not probe:return None
    current=context.get('current') or {}
    if not isinstance(current,dict):return None
    record=current.get('selected_record') or {}
    request=current.get('request') or {}
    if not isinstance(record,dict) or not isinstance(request,dict):return None
    if record.get('object_id') and record['object_id']!=probe.get('object_id'):return None
    op=context.get('source_operation') or context.get('source') or {}
    if not isinstance(op,dict):return None
    phases=op.get('phases') or ()
    phase=next((p for p in phases if p.get('id')==probe.get('phase_id')),None)
    if phases and not phase:return None
    bounds=[w for w in (probe.get('window_s'),(phase or {}).get('time_s'),
                         record.get('window_s'),current.get('window_s'),request.get('window_s')) if w is not None]
    if not bounds:return probe
    if any(not isinstance(w,(tuple,list)) or len(w)!=2 or not all(type(v) in (int,float) for v in w)
           or not -float('inf')<w[0]<=w[1]<float('inf') for w in bounds):return None
    lo=max(w[0] for w in bounds);hi=min(w[1] for w in bounds)
    return dict(probe,window_s=[lo,hi]) if lo<=hi else None


def _probe_python(cards,probe,inputs,*,window_s=None):
    """One editable command shared by both Python cards. Only load FK/GT when used."""
    from .library_index import _explicit_examples
    _explicit_examples(cards)
    names={m['name'].rsplit('.',1)[-1]for m in cards}
    mounts=probe['workbench_inputs']
    paths=['/inputs/'+mounts['result.json']['handle']]
    setup=['import sys','from agent_retarget.rua import probe_trace as pt','result_path=sys.argv[1]']
    if names<=_PROBE_TRACE:
        setup+=["trace=pt.load_trace(result_path)"]
    else:
        setup+=["p=pt.recorded_probe(result_path)","model,poses,gt,trace=p['model'],p['poses'],p['gt'],p['trace']"]
    if names&_PROBE_CONTACT:
        paths.append('/inputs/'+mounts['contact_events.npz']['handle'])
        setup+=['contact_events_path=sys.argv[2]']
    peaks=bool(names&{'contact_series','contacts_at'} and not names&{'summed_wrench','source_wrench'})
    setup+=["oid=trace['target']","print(oid,trace['window_s'],'whole trial')" if peaks else
            "print(oid,trace['window_s'],list(trace['observations'][0]['wrenches_world_com']))"]
    if peaks:
        chosen=_probe_scope(probe,dict(current=dict(window_s=window_s)))
        if not chosen:return None
        span=chosen.get('window_s')
        more=',finger_windows=True,compare_to=None' if 'contact_series' in names else ''
        setup+=['from agent_retarget.common import digest',
                "if digest(contact_events_path)!=trace['contact_events']['sha256']:raise ValueError('Wrong contact archive')",
                'events=pt.contact_series(contact_events_path)',
                "print('Object IDs in events',sorted(set(map(str,events['object_id']))))",
                'window_s='+(repr(list(span)) if span else "trace['window_s']"),
                f"window_s=pt.probe_phase_window(trace,{probe.get('phase_id')!r},window_s)",
                f'loads=pt.contact_peaks(model,events,object_id=oid,window_s=window_s{more})',
                'print(loads)']
    handles=[]
    if 'case_replay_selection.json' not in inputs:
        # Older workbenches do not infer sibling mounts from argv.
        handles=[mounts[r]['handle'] for r in sorted(set().union(*map(_probe_roles,cards)))]
        if names-_PROBE_TRACE:handles.append('original_native_reference.npz')
    # follow_gt also accepts caller-supplied material points. Its optional
    # loaded-point example uses the same probe without shifting argv slots.
    if 'follow_gt' in names and 'contact_events.npz' in mounts and not names&_PROBE_CONTACT:
        handles.append(mounts['contact_events.npz']['handle'])
    for m in cards:
        fn=m['name'].rsplit('.',1)[-1]
        m['probe_input']='probe_python'
        example=m.get('example','')
        if fn in _PROBE_TRACE:
            if fn=='support_series':example='times,loads=support_series(trace,object_id=oid)'
            example=example.replace("probe['trace']",'trace')
            if fn=='measure_support_windows':
                selected=f"pt.probe_phase_window(trace,{probe.get('phase_id')!r},{probe.get('window_s')!r})"
                example=("windows=[window_s]\n"+example.replace('loads=','support=') if peaks else
                         f"windows=[{selected}]  # replace with measured subwindows\n"+example)
        elif fn in ('recorded_probe','object_gt'):
            example=("row=gt['objects'][oid]\n# For pair GT add relative_to=other to recorded_probe above.\n"
                     "# pair=gt['relative_pairs'][oid,other]")
        elif fn=='contacts_at':
            example='pairs=contacts_at(model,contact_events_path,t_s,object_id=oid)  # exact endpoint, optional other_geom=pad'
        elif fn=='probe_station_reader':
            example=('events,station=probe_station_reader(p,result_path,object_id=oid,side=side)\n'
                     'j,point=station(contact_index)  # choose loaded hand event. Use point at a later sample in follow_gt.')
        elif fn=='sim_frame':
            example='frame=sim_frame(model,poses,k,bodies=[p["body"]],hands=[side],trace=trace)  # missing efforts unknown'
        elif fn=='source_wrench':example=example.replace('p=probe; ','')
        elif fn in ('material_station_series','surface_series'):example=example.replace('object_body',"p['body']")
        elif fn in ('follow_gt','guide_grip','gt_material_correction'):
            example=re.sub(r'\brecord\b','p',example)
            if fn=='follow_gt' and 'contact_events.npz' not in mounts:
                example='\n'.join(line for line in example.splitlines() if 'probe_station_reader' not in line)
        if peaks and fn=='contacts_at':example=example.replace('contacts_at(model,contact_events_path,','contacts_at(model,events,')
        if peaks and fn=='contact_series':
            m['when']='Recorded finger loads. Use the ready sums or filter raw events by sample, group and geom ID.'
            example=("for side,h in loads['hands'].items():\n"
                     "    if h: print(side,h['digits'],h['finger_windows'])\n"
                     "if 'comparison' in loads: print(loads['comparison']['simultaneous'])")
        if example:m['example']=example
    use='Extend argv[2] with the relevant python import and example. Choose physical roles and times. Choose any output control parent separately.'
    if peaks:
        use='Run directly. Edit oid and window_s in argv[2]. Pair, segment and digit peaks sum points per sample.'
        if 'contact_series' in names:
            use+=(' Includes thumb with each finger, intervals and counts. Set compare_to to a second measured object ID'
                  ' for same and opposite hand overlaps, digit and total means and peaks. Missing hands are unknown.')
    return dict(tool='run_case_command',arguments=dict(argv=['python','-c','\n'.join(setup)+'\n',*paths],
        input_handles=handles,code_files=[],wait_s=20,reason='Use this recorded probe in the current calculation'),
        use=use)


def phase_invocations(current,methods,probe,context,inputs):
    """Keep a single editable invocation. The exact method page still has the full argv."""
    shown={m['name']:m for m in methods if m.get('tool')=='run_case_skill'}
    scoped=_probe_scope(probe,context)
    # Only project previously recommended station cards. Ranking is unchanged.
    from .workbench_learning import MATERIAL_STATIONS,station_template
    def station_args(name,args,card):
        if (name==MATERIAL_STATIONS and scoped and scoped.get('object_id') and scoped.get('window_s')
                and {'poses.npz','result.json','BINDINGS.json'}<=set(scoped['workbench_inputs'])
                and args.get('role_values')=={'spec_json':station_template()} and not args.get('probe')):
            card['usage']=(f"Choose one saved pose in {scoped['window_s']} s, capsule end signs and control_reference. "
                           "FK holds those object-local centerline ends at your anchors. First unchanged by default. "
                           "Or replace retain_at_s and anchor_times_s with anchors=[{time_s,station_targets_object_m}].")
            return dict(args,probe={k:probe[k]for k in ('preflight_id','probe_id')},phase_id=probe['phase_id'],
                        role_values=dict(spec_json=station_template(scoped)))
        return args
    if MATERIAL_STATIONS in shown:
        m=shown[MATERIAL_STATIONS]
        if m.get('arguments'):m['arguments']=station_args(MATERIAL_STATIONS,m['arguments'],m)
    keep=[]
    for row in current:
        name=row['name']
        inv=dict(row['invocation'])
        args=dict(inv.get('arguments_to_complete')or{})
        args=station_args(name,args,inv)
        if args.get('probe')!={k:probe[k]for k in ('preflight_id','probe_id')}:
            keep.append(row)
            continue
        if not scoped:continue
        if inv.get('kind')=='construct_control':
            selected=dict(name=name,select=['control_reference'])
            parent=(shown.get(name)or{}).get('control_reference')
            fill_current(selected,context,inputs,addressed=lambda key:bool(parent and key==parent))
            if selected.get('control_reference'):args['control_reference']=selected['control_reference']
            else:inv['select']=['control_reference']
        elif not inv.get('missing_current_handles') and (values:=_support_values(scoped,name,args)):
            args.update(role_values=values,wait_s=30)
            inv.update(status='runnable',ready=True,ready_to_run=True,
                       usage='Edit queries_json to measure other covered objects and windows. Peaks cover the whole probe.')
        m=shown.get(name)
        if m and m.get('kind')=='template' and not inv.get('missing_current_handles'):
            actual={k:v for k,v in args.items()if k not in ('name','reason','wait_s')}
            offered=dict(m.get('arguments')or{})
            if offered.get('control_reference')=='<chosen control parent>' and inv.get('select')==['control_reference']:
                offered.pop('control_reference')
            if actual==offered and inv.get('tool')==m['tool']:
                if inv.get('qualified_calculation_scope'):m['qualified_calculation_scope']=inv['qualified_calculation_scope']
                m['recommendation_basis']=row['recommendation_basis']
                continue
        if args.get('role_values'):
            # Original CLI placeholders are redundant with these exact current
            # arguments. Preserve applicability, timing, outputs and code access.
            inv.pop('example_argv',None)
            inv.pop('role_values_to_fill',None)
            inv.pop('probe_roles',None)
            text=inv.get('usage','')
            if 'Supply only current semantic roles' in text:
                rule=text.partition('invocation reuse the original workbench job with exact inputs. ')[2]
                inv['usage']=rule.partition('Supply only current semantic roles')[0]+'Edit role_values. Choose the output parent separately for control.'
        keep.append(dict(row,invocation=dict(inv,arguments_to_complete=args)))
    return keep


@lru_cache(maxsize=2048)
def _method_topic(text):
    return frozenset(language.method_concepts(text))

def phase_experience(context,results,roles,root):
    """Use the selected operation's examples when whole-task words describe other objects."""
    if ROLE!='reference.native_operation' or context.get('input_mode')=='weak':return results
    uid=context.get('source_id') or context.get('original_source_id')
    if not isinstance(uid,str) or uid not in SOURCE:return results
    op=context.get('source_operation') or {}
    phase=next((p for p in op.get('phases',()) if p.get('id')==context['_method_phase']),{})
    ids=(phase.get('object_goal') or {}).get('entities')
    if not ids or not phase.get('label'):return results
    actions,objects,_,_=SOURCE[uid]
    direction={t for t in language.concepts(phase['label']) if t[0]=='operation-element' and t in language.OPPOSITE}
    if len(direction)!=1:return results
    term=next(iter(direction));opposite=language.OPPOSITE[term]
    if term[1] not in actions:return results
    # Full sessions use reviewed entity roles. Compact contexts may carry only
    # the source card's explicit ID to name mapping and the selected phase.
    named=' '.join(roles.get(k,'') for k in ('primary','counterpart')).strip()
    names=context.get('object_roles') or {}
    if not named and isinstance(names,dict):named=' '.join(names[k] for k in ids if isinstance(names.get(k),str))
    local={v for k,v in language.concepts(named) if k=='object-name' and v in objects}
    if not local or not local<set(objects):return results
    families={key:frozenset(items) for ops,items,_,key in SOURCE.values()
              if term[1] in ops and items and set(items)<=local and opposite[1] not in ops}
    if not families:return results
    if local not in families.values():
        # A multi-object phase may mention nearby props. Only narrow further
        # with a unique labelled family including its explicit counterpart.
        receiver={v for k,v in language.concepts(roles.get('counterpart','')) if k=='object-name' and v in local}
        if not receiver or len(set(families.values()))!=1:return results
        targets=next(iter(families.values()))
        if not receiver<targets:return results
        local=targets
    from . import library_index as li,task_experience as te
    focus=context.get('method_focus') or ''
    wanted=set(language.concepts(focus));negative=set(language.concepts(focus,negative=True))
    if opposite in wanted or (direction|{('object-name',v) for v in local})&negative:return results
    data=te.catalog(root);idx=li.view(data,root)
    options={}
    for key in families:
        if families[key]!=local:continue
        for cid in idx.by_source_task.get(key,()):
            row=data[cid];owner=row['origin']
            if (cid in idx.gone or owner.get('stage')!=ROLE or not li.record_allowed(owner)
                    or any(context.get(k) and owner.get(k) not in (None,context[k]) for k in ('embodiment','input_mode'))
                    or te._case_usefulness(row)!=(True,False)):continue
            steps=row['task'].get('fast_path')
            if not steps:continue
            item=te.card(row,route='operation')
            if not compatible(item,wanted|direction,negative):continue
            # A prior hand assignment is not an instruction for this scene.
            sided=bool(re.search(r'\b(left|right)\b|[左右][手指]',item['title']+' '+steps[0],re.I))
            options[cid]=(sided,-len(_method_topic(' '.join(steps))&wanted),-len(_method_topic(steps[0])&wanted),cid)
    if not options:return results
    groups={idx.by_group[c] for c in options}
    guides=[g for g in results.get('active_guides',()) if idx.by_group.get(g['id']) in groups
            and compatible(g,wanted|direction,negative)]
    case=next((c for c in results.get('similar_cases',()) if c['id'] in options),None)
    if not guides and not case:
        row=data[min(options,key=options.get)]
        case=li.tune(te.card(row,route='operation'),idx,'operation',li.projection(root))
    return dict(results,active_guides=guides,similar_cases=[] if guides else [case],
                analogical_guides=[],analogical_cases=[],_phase_objects=tuple(sorted(local)))


def _guide_excerpt(eligible,data,context,terms):
    """Show one prior decision and a failure boundary in the existing card.
    Only original complete statements; no claim about this case or promotion.
    """
    from .library_index import record_allowed
    previous=context.get('task_experience')or{}
    for hit in eligible:
        name=hit.get('id')
        row=data.get(name)
        if not row or hit.get('counterexample') or row.get('kind')not in ('case','guide'):continue
        if not record_allowed(row.get('origin',{})):continue
        if hit.get('status')in ('historical_exact_case','historical_exact_guide'):continue
        kind=row['kind']
        task=row['task'if kind=='case'else'guide']
        steps=task.get('fast_path')or[]
        avoid=task.get('avoid')or task.get('limits')or[]
        if ROLE=='reference.scene_completion'and kind=='case':
            from .library_prelude_scope import _CASES
            selection=_CASES.get(name)
            if selection:
                steps=[steps[i] for i in selection[2] if i<len(steps)]
                avoid=[avoid[i] for i in selection[3] if i<len(avoid)]
        prior=next((v for key in ('similar_cases','active_guides')for v in previous.get(key,())
                    if v.get('id')==name),{})
        used=[v for d in (prior,hit)for k in ('first_action','title','takeaway','worked_step','pitfall')
              if isinstance((v:=d.get(k)),str)]
        def choose(rows,limit):
            if not isinstance(rows,(list,tuple)):return
            best=None;score=-1
            for text in rows[:7]:
                if not isinstance(text,str)or len(text)>limit or len(text.strip())<15:continue
                if text in used or any(text.casefold()in v.casefold()for v in used):continue
                if re.search(r'(?:/mnt/|/Users/|/inputs/|/code/|/result/|(?:workbench|task-code|job_artifact)[:_]|[a-f0-9]{20}|<private-artifact>|request_prelude_repair)',text):continue
                overlap=len(_method_topic(text)&terms)
                if prior and overlap==0:continue
                if overlap>score:best=text;score=overlap
            if best:used.append(best)
            return best
        step=choose(steps,322)
        note=choose(avoid,158)
        hint={}
        if step:hint['worked_step']=step
        if note:hint['pitfall']=note
        if hint:return name,hint
    return None

def intake(context,results,root,route,render,workbench=None,*,inputs=None):
    """Link the precise task family even if the contact strategy uses different words.
    Keep the existing semantic and physical analogy shelves. No execution or role selection.
    """
    from . import task_experience as te
    origin={k:context.get(k) for k in ('source_id','input_mode','embodiment')}
    origin['source_id']=origin['source_id'] or context.get('original_source_id')
    if workbench is not None:origin['owner_session']=str(workbench.root.parent)
    uid=uid_of(origin)
    seed=presets(origin)
    active=context.get('method_focus') if isinstance(context.get('method_focus'),str) else ''
    goal=context.get('task')
    if not active and isinstance(goal,str) and 0<len(goal)<1100:active=goal
    task=active or results.get('query') or ''
    wanted=language.concepts(task)
    negative=language.concepts(task,negative=True)
    opened=None
    def records():
        nonlocal opened
        if opened is None:opened=te.catalog(root)
        return opened
    exact=[]
    if uid and seed:
        data=records()
        gone=retired(data)
        for key,r in data.items():
            if r['kind']!='guide' or key in gone:continue
            o=r.get('origin')or{}
            if not o.get('reuse_entry')or o.get('stage')!=ROLE:continue
            if (o.get('scope')or{}).get('source_task')!=SOURCE[uid][3]:
                old=o.get('source_id')
                if old not in SOURCE or SOURCE[old][3]!=SOURCE[uid][3] or o.get('input_mode')=='weak':continue
            if any(origin.get(k)and o.get(k)and o[k]!=origin[k]for k in ('input_mode','embodiment')):continue
            choice=render(r,route=route)
            if compatible(choice,wanted,negative):exact.append(choice)
    hits=[*exact,*results.get('active_guides',[]),*results.get('similar_cases',[])]
    eligible=[hit for hit in hits if compatible(hit,wanted,negative) and not any(origin.get(k) and hit.get(k) and origin[k]!=hit[k] for k in ('input_mode','embodiment'))]
    # Only the small ranked list can trigger a verified legacy link. Avoid repeated opening on phase changes.
    if len(eligible) and not context.get('task_experience') and not any(x.get('reuse_entry') for x in eligible):
        data=records()
        for hit in eligible[:2]:
            if hit.get('id')in data:offer_archived(hit,data[hit['id']],root)
    cards=methods(eligible)
    if results.get('methods'):
        unique={}
        for m in [*methods(exact),*results['methods'],*cards]:
            if any(origin.get(k) and m.get(k) and origin[k]!=m[k] for k in ('input_mode','embodiment')):continue
            if excludes(wanted,negative)&{tuple(a.split(':',1))for a in m.get('matched_tags',())}:continue
            if m['name'] not in unique or m.get('matched_tags'):unique[m['name']]=m
        cards=list(unique.values())
    previous=context.get('task_experience') or {}
    probe=te.available_method_probe(context,inputs) if ROLE=='reference.native_operation' else None
    # A previously unbound method has a new actionable input. All other
    # repeated suggestions remain suppressed by their existing family key.
    known={m.get('name')for m in previous.get('methods',())
           if not (probe and _probe_roles(m) and _probe_roles(m)<=probe['workbench_inputs'].keys())}
    from .library_index import compact_methods,view,focus_cards,_physical_question
    # Do not advertise a current/retained alias when all we have is an
    # addressed observation. A typed draft ID is an observation, not a control.
    selection=context.get('current') if isinstance(context.get('current'),dict)else {}
    draft=selection.get('draft_id') or context.get('draft_id')
    if not isinstance(draft,str) or not re.fullmatch('[a-f0-9]{64}',draft):draft=None
    physical=_physical_question(active,has_draft=bool(draft),has_probe=bool(probe)) if active else ()
    if active and (wanted or physical):
        idx=view(records(),root)
        local=focus_cards(idx,active,route,known,hinted=physical)
        if local:
            precise=[r for r in methods(exact)if not previous and r.get('tested_uid')==uid and uid]
            cards=[*precise,*local]
    if not cards and not seed:return {}
    if inputs is not None:
        def live_scope(m):
            if m.get('name')!='installed:review-native-transition':return True
            op=(m.get('request') or {}).get('operation')
            if op not in ('grip_path_draft','draft_windows'):return True
            if draft:return False
            files=['protocol.json','EXECUTION.json','execution.npz' if op=='grip_path_draft' else 'response.npz']
            return any(all(p+f in inputs for f in files) for p in ('draft_','retained_draft_'))
        cards=[m for m in cards if live_scope(m)]
    if negative:
        # A guide can advertise a verb not present among the tags matched by search.
        veto=set(negative)-set(wanted)
        if active and not wanted:cards=[]
        if veto and cards:
            if ('operation-element','support')in veto:veto.add(('subject','support'))
            idx=view(records(),root)
            cards=[card for card in cards if card.get('name')not in idx.by_name
                   or not (idx.method_tags[idx.by_name[card['name']]]&veto)]
    if cards and (local:=results.get('_phase_objects')):
        idx=view(records(),root)
        def applicable(card):
            n=idx.by_name.get(card.get('name'))
            if card.get('name','').startswith('task-code:'):
                return n is not None and any(c['id'] in idx.items[n].get('cases',()) for c in eligible)
            names={v for k,v in idx.method_tags[n] if k=='object-name'} if n is not None else set()
            return not names or not names.isdisjoint(local)
        cards=[m for m in cards if applicable(m)]
    linked=compact_methods(cards,root,exclude=known,owner=origin)
    out={}
    if seed and not previous.get('source_tags'):out['source_tags']=seed
    if linked:
        addressed=_chosen_mounts(workbench) if context.get('current')else None
        from .library_facets import mount_digests,show_binding
        from .library_index import projection
        # A conflicting window prevents binding, without switching the
        # requested measurement to a replay or another source.
        probe=_probe_scope(probe,context)
        mounts=mount_digests(inputs,live=True)
        indexed=projection(root)if mounts else{}
        python=[]
        for i,entry in enumerate(linked[:2]):
            m=linked[i]=dict(entry)
            if probe and _bind_probe_card(m,probe) and m.get('kind')=='python':python.append(m)
            if draft and m.get('kind')=='python' and m.get('name','').endswith(('.recorded_draft','.relative_peak','.body_load')):
                handle='draft_'+draft+'_execution.npz'
                m['input_handles']=[handle]
                m['archive']='/inputs/'+handle
                m['mount']='Use this input_handles list in run_case_command. Other matching inputs follow automatically. No control parent needed for reading.'
                if m['name'].endswith('.relative_peak'):
                    m['example']=("from agent_retarget.rua.library_physics import relative_peak"+chr(10)+
                        "from agent_retarget.rua.probe_trace import recorded_draft"+chr(10)+
                        "r=recorded_draft("+repr(m['archive'])+",relative_pairs=[(oid,other)])"+chr(10)+
                        "peaks=[relative_peak(r,oid,other,w,include_world=True) for w in windows_s]"+chr(10)+
                        "# GT origins by default. For COM or material points, set body_point_m='com' or [x,y,z] in body coordinates (other_body_point_m for counterpart). time_s, position_error_m, world_relative_error_m at same sample.")
            show_binding(m,indexed.get(m['name'],{}),mounts)
            fill_current(m,context,inputs,addressed=addressed)
            tags=m.get('tags')
            if tags and all(isinstance(t,str) and ':' in t for t in tags):
                values=[t.partition(':')[2] for t in tags]
                if all(values) and len(set(values))==len(tags):m['tags']=values
            guide=next((x for x in exact if (x.get('reuse_entry')or{}).get('arguments',{}).get('name')==m['name']
                        and x.get('tested_uid')==uid and uid),None)
            if guide:m['owner_guide']=guide['id']
            if m.get('tested_uid')==uid and uid:m['source_match']='same UID, bind the current selection'
            else:m['source_match']='different or unverified source, adapt physical choices before transfer'
        if python and 'original_native_reference.npz' not in (inputs or {}):
            python=[m for m in python if m['name'].rsplit('.',1)[-1] in _PROBE_TRACE]
        if python:out['probe_python']=_probe_python(python,probe,inputs or {})
        out['methods']=linked[:2]
    if eligible and opened is not None:
        # Keep the exact owner and same catalog snapshot as the lookup above.
        selected=_guide_excerpt(eligible,opened,context,set(wanted))
        if selected:out['_selected_case_excerpt']=selected
    return out


def declared(tags,notes):
    """Per-facet expansions only. Never assign a hand from the object category."""
    found=[]
    for t in tags:
        k=facet(t['facet']);v=slug(t['value'])
        if k=='wrist' and v in ('retreat-lag','withdrawal-lag'):
            found.extend([tag('wrist','withdraw'),tag('operation-element','withdraw')])
        if k=='wrist' and v in ('bilateral-position-tracking','bimanual-position-tracking'):
            found.append(tag('hand-coordination','bilateral'))
        if k=='wrist' and term('wrist',v)=='withdraw':
            found.append(tag('operation-element','withdraw'))
    if notes:
        title=notes.split('\n',1)[0]
        # Map explicit descriptions in the author's title. The original wording
        # remains authoritative. Do not derive labels from counters, quantities or tests.
        for k,v in language.concepts(title,title=True):
            if k in ('hand-coordination','wrist') or (k=='failure'and v in ('tracking-lag','tracking-ahead')) or (k=='operation-element' and v=='withdraw'):
                found.append(tag(k,v))
    return found

def group_of(row):
    from .library_facets import display_key
    return display_key(row)

def diverse(rows,seq):
    # Prefer a different task per result on the first page. All remaining
    # records remain reachable via view:history, group filters and immutable IDs.
    seen=set();first=[];more=[]
    for name in seq:
        family=group_of(rows[name])
        if family in seen:more.append(name)
        else:seen.add(family);first.append(name)
    return first


def _tags(keys):
    return [k+':'+v for k,v in sorted(keys)]

def excludes(pairs,negative=()):
    wanted=set(pairs)
    return set(negative)|{language.OPPOSITE[x]for x in wanted if x in language.OPPOSITE and language.OPPOSITE[x] not in wanted}

def related(pairs,data,card,route,root,terms,rankings,negative=()):
    """Offer evidence by overlap with explicit missing labels. Never relax the AND result,
    rank a reverse action as executable or change the publication family key.
    """
    wanted=set(pairs)
    omit=excludes(wanted,negative)
    if not wanted:return {}
    weight={'object-name':6,'failure':5,'operation-element':4,'wrist':4,'hand-coordination':3,'grasp':3,'object-type':2}
    scores={};matched={}
    for x in wanted:
        for rid in terms.get(x,()):
            if rankings[rid]>=7:continue
            scores[rid]=scores.get(rid,0)+weight.get(x[0],2)
            matched.setdefault(rid,set()).add(x)
    diff=[]
    for rid,hits in matched.items():
        if any(rid in terms.get(ban,()) for ban in omit):continue
        if hits==wanted and rankings[rid]<4:continue
        # Missing critical dimensions such as the object or side are shown,
        # not smuggled into the direct method list.
        if len(hits)==1 and next(iter(hits))[0] not in ('object-name','failure','wrist','grasp','operation-element','object-type','technique'):continue
        diff.append(rid)
    result=[]
    for rid in diverse(data,sorted(diff,key=lambda k:(-scores[k],rankings[k],k)))[:3]:
        row=data[rid];hit=card(row,route=route)
        result.append(dict(title=hit['title'],open=hit['open'],matched_tags=_tags(matched[rid]),
                           missing_tags=_tags(wanted-matched[rid]),use='analogy only, check physical applicability'))
    return {'related':result}if result else {}

def by_language(query,data,card,route,root):
    pairs=language.concepts(query)
    if not pairs:return {}
    negative=set(language.concepts(query,negative=True))
    counts,terms,rankings=_fast_tags(data)
    ok=[x for x in pairs if x not in negative]
    if not ok:return {}
    strong=len(set(x[0] for x in ok))>=2 or any(k=='object-name' for k,_ in ok)
    exact=set.intersection(*(terms.get(x,set()) for x in ok)) if strong else set()
    for x in excludes(ok,negative):exact.difference_update(terms.get(x,()))
    ids=sorted((rid for rid in exact if rankings[rid]<=3),key=lambda rid:(rankings[rid],rid))
    cards=[];seen=set()
    for rid in diverse(data,ids)[:6]:
        row=data[rid];hit=card(row,route=route)
        offer_archived(hit,row,root)
        name=(hit.get('reuse_entry',{}).get('arguments') or {}).get('name')
        if name and name not in seen:
            cards.append(hit);seen.add(name)
        if len(cards)>=3:break
    ready=methods(cards)
    tags=_tags(ok)
    for item in ready:item['matched_tags']=tags
    if ready:return dict(methods=ready,matched_tags=tags)
    return dict(query_tags=tags,**related(ok,data,card,route,root,terms,rankings,negative))

def compatible(hit,wanted,negative):
    if not wanted and not negative:return True
    terms={(t['facet'],t['value']) for t in hit.get('tags',())if isinstance(t,dict)}
    return not (terms&excludes(wanted,negative))


# Deliberately omit remedy prose, title, goal, failures, forecasts, overlays,
# broad object categories, aliases provided by a user and method contents.
# Do not turn a diagnosis or an intended material contact into an affirmative one.
_NO_TOUCH = re.compile(
    r'\b(?:no|not|never|fails?|failure|failed|negative|false|missing|miss(?:ed|es|ing)?|avoid\w*|unlike|without|'
    r'lost|loses?|slip\w*|loss|unverified|unconfirmed|unstable|incorrect|incomplete|impossible|invalid|'
    r'reject(?:ed)?|counterexample|defect|unintended|unreachable|goal|want\w*|wish\w*|intended|possible|'
    r'desired|need\w*|plan(?:ned|ning)?|propose\w*|target|expected|pending|attempt\w*|try|trying|hypothetical|'
    r'candidate|request\w*|require\w*|air|imaginary|hypothesized|don.t|doesn.t|couldn.t|can.t|isn.t|didn.t|shouldn.t|wouldn.t|aspiration|ideal|initially|estimate\w*|would|if|may|but|should|must|instead|fake|'
    r'insufficient|prevent\w*|wrong|loss|same side|gap|premature|late|delay\w*|collis\w*|interfere\w*|'
    r'penetration|hazard|risk|pinch point|pinch zone|non|cannot|lack\w*|wanted|simulated only|nominal)\b'
    r'|无(?!名指)|缺|未|不|非|没有|丢|错|偏|失败|漏|避免|防止|尝试|假设|目标|希望|预期|打算|欲|计划|拟|要求|反例|拒|不足|干涉|相交|退化|意图|想要|落空|滑|危险|建议|待|需要|失|仅有|？|\?')
_TOUCH_PATTERNS = tuple((k, re.compile(rx))for k,rx in (
    ('operation-element:pinch',r'\b(?:pinch(?:ed|es|ing)?|pincer grip)\b|捏|指夹|夹捏'),
    ('operation-element:grip',r'\b(?:grip(?:s|ping|ped)?|grasp(?:ed|s|ing)?)\b|抓握|抓取|握持'),
    ('operation-element:brace',r'\bbrac(?:e|es|ing|ed)\b|扶稳|抵稳'),
    ('operation-element:regrasp',r'\bre ?(?:grasp|grip)(?:ping|ing|s)?\b|换握|重抓'),
    ('operation-element:handoff',r'\b(?:hand ?off|hand over|hand to hand)\b|双手交接'),
    ('operation-element:release',r'\b(?:release|released|releasing|ungrasp|let go)\b|松手|放手'),
    ('operation-element:hold',r'\b(?:hold|holding|held)\b|保持握持|持稳'),
    ('grasp:opposition',r'\b(?:opposed|opposition|opposing)\b|对指|对捏'),
    ('grasp:precision-pinch',r'\b(?:precision|fine|fingertip) pinch\b|指尖捏|精细捏'),
    ('subject:thumb',r'\b(?:thumbs?|pollex)\b|拇指'),
    ('subject:index-finger',r'\b(?:thumb (?:and )?index|index (?:finger|pad|fingertip|distal|knuckle)|forefinger)\b|食指'),
    ('subject:middle-finger',r'\b(?:middle (?:finger|pad|fingertip)|index (?:and )?middle|thumb (?:and )?middle)\b|中指'),
    ('subject:ring-finger',r'\b(?:ring (?:finger|fingertip)|middle (?:and )?ring (?:finger|pad))\b|无名指'),
    ('subject:little-finger',r'\b(?:pinky|pinkie|little (?:finger|fingertip))\b|小指'),
    ('subject:finger',r'\b(?:fingers?|digits?|fingertips?)\b|手指|指尖|指群'),
    ('subject:palm',r'\b(?:palm|palmar)\b|手掌|掌面'),
    ('subject:wrist',r'\bwrist\b|腕'),
))

@lru_cache(maxsize=2048)
def _touch_terms(text):
    x=re.sub(r'[-_\s]+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()
    if not x or len(x)>128 or _NO_TOUCH.search(x):return ()
    found={tuple(k.split(':',1)) for k,rx in _TOUCH_PATTERNS if rx.search(x)}
    if any(k=='subject'and(v.endswith('finger')or v=='thumb')for k,v in found):
        found.add(('subject','finger'))
    return tuple(sorted(found))

def owner_contact_keys(row):
    """Alias a declared contact/grasp topic. Never append a success or force claim."""
    o=row.get('origin')or{}
    if o.get('evidence_grade')in (*BAD,'historical_source_only'):return set()
    if o.get('stage')not in (None,ROLE):return set()
    body=row.get('task')or row.get('guide')or{}
    return {pair for item in body.get('tags',()) if facet(item['facet'])in ('contact','grasp')
            for pair in _touch_terms(str(item['value']))}

def compact_shelf(shelf):
    """One editable link per tested method. Keep a task guide even if a title-only search misclassified it."""
    selected=shelf.pop('_selected_case_excerpt',None)
    if selected:
        key,excerpt=selected
        for item in (*shelf.get('active_guides',()),*shelf.get('similar_cases',())):
            if item['id']==key:
                if excerpt.get('pitfall') and any(str(item.get(field)or'').strip()==excerpt['pitfall'].strip() for field in ('limit','first_action','takeaway','when')):
                    excerpt={k:v for k,v in excerpt.items() if k!='pitfall'}
                item.update(excerpt)
                break
    methods=shelf.get('methods') or []
    if not methods:return shelf
    # Keep concrete probe/parent bindings and current overrides intact. A second
    # unbound card with the same editable roles and only obsolete manual file
    # placeholders makes deterministic mounts appear to need user input.
    if shelf.get('current_methods'):
        byname={x['name']:x for x in methods if x.get('tool')=='run_case_skill'}
        keep=[];exact=set()
        for short in shelf['current_methods']:
            name=short.get('name')
            m=byname.get(name)
            if not m:
                keep.append(short);continue
            inv=short.get('invocation')or{}
            if inv.get('ready_to_run')or inv.get('ready'):
                if m.get('check_on_change') and not short.get('check_on_change'):
                    short=dict(short,check_on_change=m['check_on_change'])
                keep.append(short);exact.add(name);continue
            args=inv.get('arguments_to_complete')or{}
            ov=args.get('input_overrides')or{}
            auto=set(m.get('auto_inputs')or[])
            missing=set(inv.get('missing_current_handles')or[])
            vals=m.get('arguments')or{}
            if (inv.get('status')=='needs_binding' and ov and set(ov)<=auto and missing<=auto
                    and all(s=='<exact current input handle>' for s in ov.values())
                    and all(k in ('name','reason','wait_s','input_overrides')or vals.get(k)==v for k,v in args.items())
                    and args.get('name')==name and not inv.get('probe')):
                continue
            keep.append(short)
        shelf['current_methods']=keep
        if exact:
            methods=shelf['methods']=[m for m in methods if m['name']not in exact]
    selected={r['name']:i for i,r in enumerate(methods)}
    confirmed={r['owner_guide']for r in methods if r.get('owner_guide')}
    # Only promote a tested guide for this exact source and selected method.
    # A group, a title or a similar scene is never sufficient.
    active=shelf.get('active_guides',[])
    for row in list(shelf.get('analogical_guides',[])):
        if row['id'] in confirmed and not active:
            shelf['analogical_guides'].remove(row)
            active.append(row)
    for key in ('active_guides','similar_cases','analogical_cases','analogical_guides'):
        for row in shelf.get(key,()):
            if row.get('historical_code'):
                # A directly selectable method already has the same open/edit address.
                rest=[h for h in row['historical_code'] if h.get('id') not in selected]
                if rest:row['historical_code']=rest
                else:row.pop('historical_code')
            method=row.get('method')or{}
            name=method.get('name')
            if name not in selected:continue
            i=selected[name];m=methods[i]
            invocation=method.get('invocation',{})
            # Explicit specialized template contracts stay as they were.
            if invocation.get('status') not in ('owner_tested_template','engineering_qualified_template'):continue
            args=invocation.get('arguments_to_complete')or{}
            if (not method.get('open') or args.get('name')!=name or invocation.get('name')!=name or
                    invocation.get('tool')!='run_case_skill' or 'select' not in m or
                    m.get('tool')!='run_case_skill' or m.get('code_files')!=[name]):continue
            # Compare every unbound or already chosen role. Never discard
            # a different fixed value, a required slot, or an additional input.
            pending=set(m.get('select',()))
            def covered(key,template):
                path=key.split('.',1)
                value=m.get(path[0])
                if len(path)>1:value=(value or {}).get(path[1]) if isinstance(value,dict)else None
                if value==template and value is not None:return True
                if isinstance(template,str) and template.startswith('<') and template.endswith('>'):
                    return key in pending or value is not None and value!=''
                return False
            if not all(covered(k,v) for k,v in args.items()if k not in ('name','reason','wait_s','request')):continue
            if not all(covered('request.'+k,v)for k,v in (args.get('request')or{}).items()):continue
            mounts=invocation.get('code_mounts')or{}
            if mounts.get('code_files',[name])!=[name] or invocation.get('missing_current_handles'):continue
            if mounts.get('read') and any(v!=name+'/'+k for k,v in mounts['read'].items()):continue
            if mounts.get('read'):m['code_files_in_method']=list(mounts['read'])
            if invocation.get('required_input_handles'):m['auto_inputs']=invocation['required_input_handles']
            # The one entry has all roles. Preserve the original opening path for edits.
            row['method']=dict(name=name,open=method['open'],invocation_already_shown=True,method_index=i)
            m['tool']='run_case_skill'
            m['select']=list(dict.fromkeys(m['select']))
    return shelf


def _chosen_mounts(bench):
    # The Workbench intentionally keeps addressed references and drafts out
    # of its ambient inventory. Ask only for an explicit current selection.
    resolve=getattr(bench,'resolve_input',None)
    if not resolve:return None
    from .library_jobs import ToolFeedbackError
    @lru_cache(maxsize=2)
    def present(name):
        match=re.fullmatch(r'(preflight)_([0-9a-f]{64})_reference[.]npz|(draft)_([0-9a-f]{64})_execution[.]npz',name)
        if not match:return False
        try:row=resolve(name)
        except (OSError,KeyError,TypeError,ValueError,ToolFeedbackError):return False
        if not isinstance(row,dict) or not row.get('path') or not re.fullmatch('[0-9a-f]{64}',str(row.get('sha256',''))):return False
        if match[1]:
            # Some readers can expose a draft under a preflight alias. Never
            # promote that alias, even when both used identical trajectory data.
            return (row.get('preflight_id')==match[2] and not row.get('draft_id') and
                    row.get('reference_version')in (None,row['sha256']))
        return row.get('draft_id',match[4])==match[4] and not row.get('preflight_id')
    return present

def fill_current(card,context,inputs,*,addressed=None):
    """Use only explicit, singular selections. The Workbench still verifies the live handle."""
    if not card.get('name','').startswith(('workbench:','task-code:')):return
    if context.get('stage') not in (None,ROLE):return
    c=context.get('current')
    if c is None and ROLE=='reference.kinematics' and context.get('seed')=='parent' and not context.get('task_experience'):
        # Entry context names its own seed. A phase offer must never choose it in
        # place of a staged guide.
        if {'compiled_reference.npz','compiled_model.mjb'}<=set(inputs or ()):c={'candidate_id':'parent'}
    if not isinstance(c,dict) or not isinstance(c.get('request',{}),dict):return
    def value(k):
        a=c.get(k);b=c.get('request',{}).get(k)
        if a is not None and b is not None and a!=b:return None
        return b if a is None else a
    def matched(k,pattern):
        v=value(k)
        return v if isinstance(v,str) and re.fullmatch(pattern,v) else None
    select=list(card.get('select') or ())
    req=dict(card.get('request')or{})
    if ROLE=='reference.scene_completion':
        handle=matched('scene_handle',r'(?:scene_[0-9]+|native_scene_[0-9a-f]{20}|source_scene)')
        if handle and 'scene_handle'in select and not card.get('scene_handle') and not req.get('scene_handle'):
            card['scene_handle']=handle
            select.remove('scene_handle')
    elif ROLE=='reference.kinematics':
        pick=matched('candidate_id',r'(?:parent|[0-9a-f]{64})')
        key='request.candidate_id'
        if pick and key in select and req.get('candidate_id') in (None,'<current candidate_id or parent>','<selected candidate_id or parent>'):
            req['candidate_id']=pick
            select.remove(key)
            win=value('window_s')
            params=req.get('parameters')
            if (isinstance(params,dict) and params.get('window_s')==['<start_s>','<end_s>']
                    and isinstance(win,(tuple,list)) and len(win)==2 and all(type(s)in (int,float) for s in win)
                    and 0<=win[0]<win[1]<float('inf')):
                req['parameters']=dict(params,window_s=list(win))
                if len(params)==1 and 'request.parameters'in select:select.remove('request.parameters')
    elif ROLE=='reference.native_operation':
        parent=matched('control_reference',r'(?:/inputs/)?(?:[0-9a-f]{64}|(?:preflight_[0-9a-f]{64}|compiled|parent_compiled)_reference[.]npz)')
        if parent:
            parent=parent.removeprefix('/inputs/')
            if re.fullmatch(r'[0-9a-f]{64}',parent):parent='preflight_'+parent+'_reference.npz'
        # A probe, a draft, a remembered Job, or a model match alone never selects a control.
        if (parent and 'control_reference'in select and not card.get('control_reference')
                and (card.get('arguments')or{}).get('control_reference') in (None,'<chosen control parent>')
                and 'control_reference' not in req and not req.get('preflights')
                and (not parent.startswith('preflight_') or
                     all(s.get('preflight_id')in (None,parent.split('_')[1]) for s in (c,c.get('request',{}))))
                and (parent in (inputs or {}) or addressed and addressed(parent))):
            card['control_reference']=parent
            args=card.get('arguments')or{}
            if args.get('control_reference')=='<chosen control parent>':
                card['arguments']=dict(args,control_reference=parent)
            select.remove('control_reference')
        draft=matched('draft_id',r'[0-9a-f]{64}')
        if (draft and req.get('drafts')==['<selected draft_id>']
                and all(src.get('drafts') in (None,[draft]) for src in (c,c.get('request',{})))
                and 'request.drafts'in select
                and ('draft_'+draft+'_execution.npz' in (inputs or{}) or addressed and addressed('draft_'+draft+'_execution.npz'))):
            req['drafts']=[draft]
            select.remove('request.drafts')
    if req:card['request']=req
    card['select']=select

# Site-owned seed data is provided only in the hash-bound deployment build.
