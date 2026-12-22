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
def _family_hash(scope):
    raw=json.dumps(scope,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()

def strong_predecessor_key(scope):
    if scope.get('stage')!='reference.kinematics' or not scope.get('source_task'):return None
    other=dict(scope)
    if 'input-mode' not in scope:other['input-mode']=['strong']
    elif scope['input-mode']==['strong']:other.pop('input-mode')
    else:return None
    return _family_hash(other),other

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
    # A confirmed successor can inherit the same task's older storage key.
    # The input authority on the actual origin stays unchanged.
    if origin.get('supersedes_case'):
        prior=strong_predecessor_key(scope)
        if prior and (origin.get('family_key'),origin.get('scope'))==prior:return prior
    return _family_hash(scope),scope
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
            card['reuse_entry']=jobs.offer(spec,brief=True)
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


ROLE='reference.kinematics'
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
LAUNCH_NOTE=(' For a tested Library method pass just name, reason and your selection. No input_handles, path or digest needed. '
             'Use request.inputs={"0":{"job":current_job}} for the first prior output if listed. No path needed for matching names. ' 
             'Inside run(context) after choosing i, '
             'run_case_skill(name=hit["methods"][i]["name"], reason=purpose, '+GOAL_ARG+', wait_s=30). '
             'Call with named parameters. To adapt code use request.edits=[{"old":...,"new":...}] on a unique source span, or mount code_files=[name].')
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
        if args.get('request'):row['request']=dict(args['request'])
        if args.get('probe'):row['probe']=args['probe']
        for field in ('slots','slot_to_argv','input_example'):
            if ref.get(field):row[field]=ref[field]
        if ref.get('binding'):row.update(ref['binding'])
        seen.add(name);out.append(row)
    return out



def _k_task_steps(idx,uid,seed,wanted,negative,route,phases=()):
    """Choose one reusable K step for this complete source task only."""
    from .library_index import eligible,slot_rank,quality_rank,TASK_NAMES
    names={('object-name',v)for v in seed['object-name']}
    for assembly,members in language.ASSEMBLIES.items():
        if any(('object-name',member)in names for member in members):names.add(('object-name',assembly))
    operations={('operation-element',v)for v in seed['operation-element']}
    primary=operations-{('operation-element',v)for v in ('hold','place-on','rearrange')}
    annotated=names|operations
    spoken=annotated.intersection(wanted)
    first=next((t for t in wanted if t in names),None)
    labels=' '.join(x['label']for x in phases if isinstance(x,dict) and isinstance(x.get('label'),str))
    confirmed=names.intersection(language.concepts(labels))if labels else set()
    ban=excludes(operations,negative)
    same=idx.by_tag.get(('task-class',slug(TASK_NAMES[uid])),set())
    focused_items={t for t in spoken if t[0]=='object-name'}
    focused_ops={t for t in spoken if t[0]=='operation-element'}
    ids=set().union(*(idx.by_tag.get(t,()) for t in names))
    ranks={}
    for n in ids:
        m=idx.items[n]
        if m['kind']!='script' or n in idx.previous or not eligible(m) or slot_rank(m):continue
        if 'reference.npz' not in (m.get('outputs')or()):continue
        tags=idx.method_tags[n]
        if tags&ban:continue
        matched=tags&names
        physical=tags&primary
        supported=m.get('engineering_qualified')and len(matched)>1 and bool(tags&operations)
        if n not in same and not supported:
            if not physical:continue
            if not (first in matched or len(matched)>1 or (physical&focused_ops and matched&focused_items) or matched&confirmed):continue
            if {t for t in tags if t[0]=='object-name'}-names:continue
        rank=(not supported,n not in same,not bool(physical),first not in matched,-len(matched),
              -len(tags&spoken),quality_rank(m),idx.rank(n))
        ranks[n]=rank
    for n in idx.distinct(sorted(ranks,key=ranks.__getitem__)):
        rendered=idx.render([n],route,annotated,max_count=1,ranked=True)
        if not rendered or rendered[0].get('kind')!='script':continue
        entry=rendered[0]
        entry['applies_to']='Matched step only.'
        return [entry]
    return []

def _strong_operation(route):
    import os
    return route=='operation' and os.getenv('DEX_RUA_KINEMATIC_LIBRARY')=='strong'

def _k_parent_inputs(bench,inputs):
    """Provider paths alone lack hashes. Use only this adapter's explicit seed."""
    from pathlib import Path
    resolve=getattr(bench,'kinematic_inputs',None)
    if not callable(resolve):return inputs
    try:
        confirmed=resolve('parent')
        result=dict(inputs or {})
        for key,meta in confirmed.items():
            if key not in result:continue
            path,row=result[key]
            if Path(meta['path']).resolve()!=Path(path).resolve() or (
                    row and row.get('sha256') not in (None,meta['sha256'])):
                return {}
            result[key]=(path,dict(row or {},sha256=meta['sha256']))
        return result
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):return {}

def _k_same_inputs(idx,context,inputs,ban,route):
    """Offer a tested edit only on its source, card, input bytes and active case."""
    from .library_index import record_allowed,slot_rank,eligible
    from . import library_jobs as jobs
    uid=context['source_id']
    def digest(key):
        row=(inputs or {}).get(key)
        if isinstance(row,(tuple,list)) and len(row)==2:row=row[1]
        if isinstance(row,dict):return row.get('sha256')
    card=digest('task_card.json')
    if not card or card!=context['source_card_sha256']:return
    same={}
    for case in idx.by_source_task.get(SOURCE[uid][3],()):
        o=idx.data[case]['origin']
        if (case in idx.gone or not record_allowed(o) or o.get('stage')!=ROLE or o.get('input_mode')!='strong'
                or o.get('source_id')!=uid or o.get('source_task_card_sha256')!=card
                or context.get('embodiment') and o.get('embodiment') not in (None,context['embodiment'])):continue
        retired={item['method'] for g in idx.by_guide[case] if g not in idx.gone
                 for item in idx.data[g]['guide'].get('retired_for_this_family',())}
        removed={idx.items[idx.by_name[k]]['key'] for k in retired if k in idx.by_name}
        for i in idx.by_case[case]:
            row=idx.items[i]
            if (i in idx.previous or not eligible(row) or row['kind']!='script' or slot_rank(row) or row['key'] in removed
                    or 'reference.npz'not in (row.get('outputs') or ()) or idx.method_tags[i]&ban):continue
            tested=row.get('tested_binding') or {}
            if not {'model.mjb','reference.npz'}<=tested.keys():continue
            if any(digest('compiled_'+k)!=v for k,v in tested.items()):continue
            same[i]=case
    for i in idx.distinct(sorted(same,key=idx.rank)):
        row=idx.items[i]
        try:
            spec=jobs.load(row['name'])
            q=spec['request']
            if spec.get('stage')!=ROLE or spec['receipt'].get('job')!=row.get('job'):continue
            if not {'compiled_model.mjb','compiled_reference.npz'}<=q['inputs'].keys():continue
            if any(not v.get('sha256') or v['sha256']!=digest(k) for k,v in q['inputs'].items()):continue
            found=idx.render([i],route,need={('case',same[i])},max_count=1)
        except (KeyError,ValueError,TypeError,OSError,jobs.ToolFeedbackError):continue
        if found and found[0].get('kind')=='script':
            return dict(found[0],case=same[i],tested_uid=uid,match_basis='same source and tested inputs')

def _k_part_options(inputs,context,roles):
    """Show current choices only. A phase can mention several hands and unpaired parts."""
    from pathlib import Path
    try:
        source=inputs['task_card.json']
        path=Path(source[0])
        if not path.is_file():return
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=context['source_card_sha256']:return
        card=json.loads(raw)['card']
        parts=card['parts']
        phases={p['id']:p for p in card['phases']}
        if len(phases)!=len(card['phases']):return
        owner={r['id']:r['entity_id'] for r in parts}
        if len(owner)!=len(parts):return
    except (OSError,KeyError,ValueError,TypeError,IndexError):return
    choices=[]
    for phase,actor in roles:
        original=phases.get(phase['id']) or {}
        if not any(all(r.get(k)==actor.get(k) for k in ('entity_id','hand','behavior'))
                   for r in original.get('grasp_relationships',())):continue
        ids=[p for p in (phase.get('object_goal') or {}).get('parts',())
             if owner.get(p)==actor['entity_id'] and p in original.get('part_ids',())]
        if ids:
            choices.append([phase['id'],actor['hand'],actor['entity_id'],ids])
    return choices

def _k_current_steps(idx,context,inputs,seed,wanted,negative,route,cards,bench):
    """An adaptable historical program and a current calculation are different offers."""
    from .library_index import eligible,slot_rank
    source=context['source']
    by_id={p['id']:p for p in source.get('phases',()) if isinstance(p,dict) and isinstance(p.get('id'),str)}
    roles=[(by_id[r['phase_id']],a) for r in source.get('grasp_phase_index',()) if isinstance(r,dict)
           and r.get('phase_id') in by_id for a in r.get('actors',()) if isinstance(a,dict)
           and a.get('hand') in ('left','right') and isinstance(a.get('entity_id'),str)]
    ops={('operation-element',v)for v in seed['operation-element']}
    ban=excludes(ops|set(wanted),negative)
    direct=_k_same_inputs(idx,context,inputs,ban,route)
    if direct:return [direct]
    if not roles or not {'compiled_model.mjb','compiled_reference.npz','task_card.json'}<=set(inputs or ()):return cards
    active={ASSET_NAMES.get(slug(a['entity_id'])) for _,a in roles}-{None}
    if not active:return cards
    objects={('object-name',v) for v in active}
    # The scene inventory contains idle objects. Restrict examples to active
    # hands first, or a paired support in the same phase as the active object.
    narrow=dict(seed)
    narrow['object-name']=[v for v in seed['object-name'] if v in active]
    specific=_k_task_steps(idx,context['source_id'],narrow,wanted,negative,route,tuple(by_id.values()))
    if specific:cards=specific
    def relevant_example(row):
        n=idx.by_name.get(row['name'])
        if n is None or n in idx.previous or idx.method_tags[n]&ban:return False
        targets={v for k,v in idx.method_tags[n] if k=='object-name'}
        if not targets&active:return False
        if targets<=active:return True
        for p,a in roles:
            if ASSET_NAMES.get(slug(a['entity_id'])) not in targets:continue
            group=(p.get('object_goal') or {}).get('entities') or ()
            if targets<={ASSET_NAMES.get(slug(e)) for e in group if isinstance(e,str)}:return True
        return False
    gripping=[(p,a) for p,a in roles if a.get('behavior') in ('acquiring','maintaining','bracing','adjusting')]
    def targets(actor):
        name=ASSET_NAMES.get(slug(actor['entity_id']))
        if not name:return set()
        # Glass rod, stirring rod and a pencil can share a shaft operation.
        # A broad category such as slender cannot establish an eligible shaft.
        return {('object-name',name)}|{('object-type',v) for v in TYPES.get(name,()) if v=='rod'}
    fits=set().union(*(targets(a) for _,a in gripping))
    slots=idx.by_tag.get(('subject','reference'),())
    candidates=[]
    for n in slots:
        item=idx.items[n]
        if (not item.get('engineering_qualified') or item.get('scope')!='general' or item['kind']!='script'
                or n in idx.previous or not eligible(item) or slot_rank(item)):continue
        tags=idx.method_tags[n]
        if tags&ban or 'reference.npz' not in (item.get('outputs') or ()):continue
        names={t for t in tags if t[0]=='object-name'}
        if names and not tags&fits:continue
        if not names and not (('subject','collision')in tags and ('subject','joint')in tags):continue
        candidates.append((not bool(names),idx.rank(n),n))
    best=idx.render([n for _,_,n in sorted(candidates)],route,objects|fits|ops,max_count=2,ranked=True)
    offer=next((r for r in best if r.get('kind')=='script'),None)
    if not offer:return cards
    # For an unclassified edit use a real bound role if one exists. Select
    # neither a hand nor a geometric objective from the activity label.
    if not offer.get('parameters',{}).get('left') and hasattr(bench,'kinematic_construct'):
        bound=bench.kinematic_construct()
        if bound.get('roles'):
            options=[n for n in idx.by_tag.get(('subject','ik'),())
                     if idx.items[n]['key']=='installed:kinematic-workbench#construct' and not idx.method_tags[n]&ban]
            if options:offer=idx.render(options,route,ops,max_count=1)[0]
    if offer['kind']=='installed':
        offer['match_basis']='Bound hand roles. Choose the action and offsets.'
    elif 'left' in (offer.get('parameters') or {}):
        offer['match_basis']='Current grasp phase and object. Choose the surface and fit.'
        named=idx.method_tags[idx.by_name[offer['name']]] & fits
        relevant=[(p,a)for p,a in gripping if targets(a)&named]
        options=_k_part_options(inputs,context,relevant)
        if options:
            offer['part_options']=options[:5]
            offer['use']='Choices [phase, hand, object, part IDs]. Select a supported face, mode and interval. Pinch needs one elongated collision shape along local z.'
        else:
            offer['use']='Current phase and part IDs. Check the owning object and hand before choosing.'
            offer['phase_parts']={p['id']:(p.get('object_goal') or {}).get('parts',[]) for p,_ in relevant[:5]}
    else:
        offer['match_basis']='Optional hand geometry edit. No overlap is inferred.'
        offer['use']='For unwanted overlaps only. request.parameters can restrict sides, joint_names and window_s.'
    # Preserve a concrete case implementation as an editable alternative. Do not
    # suggest the unedited historical hand IDs/times as defaults for this case.
    for old in cards:
        if old['name']==offer['name']:continue
        if old.get('kind')!='script' or old.get('match_basis') or old.get('signature'):continue
        if not relevant_example(old):continue
        return [offer,dict(old,match_basis='editable case example',
             use='Adapt source IDs, hands and timing with request.edits or import code_files before running.')]
    return [offer]


@lru_cache(maxsize=2048)
def _method_topic(text):
    return frozenset(language.method_concepts(text))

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
    actual=context.get('kinematic_input_mode')
    if actual and origin['input_mode'] and actual!=origin['input_mode']:return {}
    origin['input_mode']=actual or origin['input_mode']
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
    known={m.get('name')for m in previous.get('methods',())}
    from .library_index import compact_methods,view,focus_cards
    if active and wanted and (uid or known or results.get('query')!=active or not any(k in ('object-name','object-type','grasp') for k,v in wanted)):
        idx=view(records(),root)
        local=focus_cards(idx,active,route,known)
        if local:
            precise=[r for r in methods(exact)if not previous and r.get('tested_uid')==uid and uid]
            cards=[*precise,*local]
    if any(k in ('object-name','object-type','grasp')for k,v in wanted):
        from .library_index import grounded
        # Reuse the resolved public search. A context-only case step cannot
        # silently become a direct recommendation after the search rejected it.
        if not uid and not known and results.get('query')==active:
            cards=results.get('methods')or []
        else:
            idx=view(records(),root)
            from .library_index import _guide_measurement
            generic=_guide_measurement(idx,active,set(wanted),set(negative),route,known) if active else []
            cards,near=grounded(idx,cards,wanted,negative)
            if generic:cards=generic+cards
    if (ROLE=='reference.kinematics' and seed and not previous and not active and not exact
        and context.get('kinematic_input_mode')=='strong' and context.get('source_id')==uid
        and isinstance(context.get('source'),dict) and context.get('source_card_sha256')
        and context['source_card_sha256']==context['source'].get('task_card_sha256')
        and te._statement(context['source'].get('activity'))==task):
        idx=view(records(),root)
        choice=_k_task_steps(idx,uid,seed,wanted,negative,route,context['source'].get('phases')or())
        if choice:cards=choice
        from .library_index import KIN
        if KIN and _strong_operation(route) and context.get('stage',ROLE)==ROLE and context.get('seed')=='parent' and context.get('current') is None:
            inputs=_k_parent_inputs(workbench,inputs)
            cards=_k_current_steps(idx,context,inputs,seed,wanted,negative,route,cards,workbench)
    if (active and ROLE=='reference.kinematics' and _strong_operation(route)
            and {('failure','penetration'),('subject','collision')} & (set(wanted)|set(negative))):
        from .library_index import _hand_overlap
        cards=_hand_overlap(view(records(),root),active,route,cards,known)
    if not cards and not seed:return {}
    if negative:
        # A guide can advertise a verb not present among the tags matched by search.
        veto=set(negative)-set(wanted)
        if active and not wanted:cards=[]
        if veto and cards:
            if ('operation-element','support')in veto:veto.add(('subject','support'))
            idx=view(records(),root)
            cards=[card for card in cards if card.get('name')not in idx.by_name
                   or not (idx.method_tags[idx.by_name[card['name']]]&veto)]
    if active and not any(k in ('object-name','object-type','grasp')for k,v in wanted):
        from .library_index import _guide_measurement
        knots=_guide_measurement(idx,active,set(wanted),set(negative),route,known) if wanted else []
        if knots and knots[0].get('kind')=='installed':cards=knots+cards
    # A task-find result already resolved the query, including exclusions and
    # the distinction between inspecting geometry and constructing a new guide.
    if ROLE=='reference.kinematics' and active and not uid and not previous and results.get('query')==active and _strong_operation(route):
        cards=results.get('methods') or []
    linked=compact_methods(cards,root,exclude=known,owner=origin)
    out={}
    if seed and not previous.get('source_tags'):out['source_tags']=seed
    if linked:
        from .library_facets import mount_digests,show_binding
        from .library_index import projection
        mounts=mount_digests(inputs,live=True)
        indexed=projection(root)if mounts else{}
        for m in linked[:2]:
            show_binding(m,indexed.get(m['name'],{}),mounts)
            if (m['name']=='installed:kinematic-workbench'and (m.get('request')or{}).get('operation')=='construct'
                    and hasattr(workbench,'kinematic_construct')):
                row=workbench.kinematic_construct()
                if row.get('roles'):
                    m['request']=dict(m['request'],recipe=row['arguments_to_complete']['request']['recipe'])
                    m['roles']=row['roles'][:3]
                    m['when']=row['edit']+' Open installed:kinematic-workbench for all roles.'
                else:m['when']=row.get('use',m.get('when'))
            # Fixed, owner-authored digit edits may encode exact time and addresses.
            # A matching word alone cannot bind their historical parameters.
            info=indexed.get(m['name'],{})
            tested=info.get('tested_binding') or {}
            seen=mounts.get('compiled_',{})
            if (ROLE=='reference.kinematics' and ('failure','oscillation') in wanted
                    and 'fixed source timing' in (m.get('check_on_change') or ())
                    and not (uid and uid==m.get('tested_uid') and {'model.mjb','reference.npz'}<=tested.keys()
                             and all(seen.get(k)==v for k,v in tested.items()))):
                m['match_basis']='editable case example'
                m['use']='Rebind the finger channels, source window and geometry with request.edits or import code_files.'
                m['request']={k:v for k,v in (m.get('request') or {}).items() if k!='candidate_id'}
                m['select']=list(dict.fromkeys([*(m.get('select') or ()), 'request.candidate_id','request.edits']))
            else:fill_current(m,context,inputs)
            tags=m.get('tags')
            if tags and all(isinstance(t,str) and ':' in t for t in tags):
                values=[t.partition(':')[2] for t in tags]
                if all(values) and len(set(values))==len(tags):m['tags']=values
            guide=next((x for x in exact if (x.get('reuse_entry')or{}).get('arguments',{}).get('name')==m['name']
                        and x.get('tested_uid')==uid and uid),None)
            if guide:m['owner_guide']=guide['id']
            if m.get('match_basis')=='same source and tested inputs':m['source_match']='same UID and original input digests'
            elif m.get('match_basis') and m.get('match_basis')!='editable case example':m['source_match']='current bound inputs, choose physical parameters'
            elif m.get('match_basis')=='editable case example':m['source_match']='no same-input proof, adapt before running'
            elif m.get('tested_uid')==uid and uid:m['source_match']='same UID, bind the current selection'
            else:m['source_match']='different or unverified source, adapt physical choices before transfer'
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


def fill_current(card,context,inputs):
    """Use only explicit, singular selections. The Workbench still verifies the live handle."""
    if not card.get('name','').startswith(('workbench:','task-code:')) and card.get('name')!='installed:kinematic-workbench':return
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
            if (card.get('name')=='installed:kinematic-workbench' and req.get('operation')=='clearance'
                    and req.get('window_s')==['<start_s>','<end_s>'] and 'request.window_s'in select
                    and isinstance(win,(tuple,list)) and len(win)==2
                    and all(type(s)in (int,float) for s in win) and 0<=win[0]<win[1]<float('inf')):
                req['window_s']=list(win)
                select.remove('request.window_s')
            params=req.get('parameters')
            explicit=[x.get('parameters',{}) for x in (c,c.get('request',{}))]
            if (params is None and 'window_s'in (card.get('parameters')or{})
                    and (card.get('parameter_defaults')or{}).get('window_s',False) is None
                    and all(isinstance(opts,dict) and not opts for opts in explicit)):
                params={'window_s':['<start_s>','<end_s>']}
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
        if (parent and parent in (inputs or {}) and 'control_reference'in select and not card.get('control_reference')
                and 'control_reference' not in req and not req.get('preflights')
                and (not parent.startswith('preflight_') or
                     all(s.get('preflight_id')in (None,parent.split('_')[1]) for s in (c,c.get('request',{}))))):
            card['control_reference']=parent
            select.remove('control_reference')
        draft=matched('draft_id',r'[0-9a-f]{64}')
        if (draft and ('draft_'+draft+'_execution.npz')in (inputs or{})and req.get('drafts')==['<selected draft_id>']
                and all(src.get('drafts') in (None,[draft]) for src in (c,c.get('request',{})))
                and 'request.drafts'in select):
            req['drafts']=[draft]
            select.remove('request.drafts')
    if req:card['request']=req
    card['select']=select

# Site-owned seed data is provided only in the hash-bound deployment build.
