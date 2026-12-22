"""Tag projections from an owner's work. No script imports and no execution during indexing."""
from functools import lru_cache
import hashlib
import json
import re
from . import library_policy as policy
from . import library_language as lang
from . import library_terms as terms
from .library_vocabulary import DISPLAY,TASK_NAMES

ROLE='reference.native_operation'
# Functional names that can be resolved without assuming an object, a grasp, or a successful result.
FUNCTIONS={
'replay_load_intervals':('measure compare', 'load-interval contact-load replay contact support hand', 'handoff release hold'),
'directed_station':('measure compare', 'axis-error object-gt material-point pose', 'tilt'),
'signed_pair_yaw':('measure compare', 'signed-yaw relative-pose object-gt', 'twist rotate'),
'shared_lead':('fit compute', 'shared-lag tracking velocity source-clock continuity interpolation', 'transfer'),
'measured_hinge':('read measure','pose motion joint','rotate'),
'relative_peak':('compare measure','object-gt relative-pose draft center-of-mass material-point',''),
'body_load':('read measure','contact-load torque draft center-of-mass','hold'),
'follow_gt':('build fit','object-gt material-point control jacobian wrist finger','grip hold'),
'selected_parent':('read','control reference actuator binding',''),
'probe_station_reader':('read measure convert','probe material-point contact-load finger contact','grip'),
'inventory':('read','hand joint actuator wrist palm finger',''),
'select_surface':('read','hand material-point geometry',''),
'material_jacobian':('compute','jacobian material-point hand finger wrist',''),
'recorded_probe':('read','probe contact-load object-gt pose',''),
'recorded_draft':('read','draft contact-load object-gt pose',''),
'sim_frame':('read','hand palm finger wrist mass center-of-mass gravity inertia contact-load friction',''),
'load_arrays':('read','motion',''),
'object_gt':('compare compute','object-gt pose relative-pose motion',''),
'state_samples':('read','motion joint',''),'load_trace':('read','motion',''),
'pose_samples':('read','pose motion',''),'contact_series':('measure read','contact contact-load',''),
'contacts_at':('measure read','contact contact-load geometry',''),
'measure_support_windows':('measure','contact-load support probe','support'),
'first_load_loss':('analyze measure','contact-load support probe','hold'),
'surface_series':('read','material-point geometry',''),
'material_station_series':('compute','material-point slip',''),
'pose_errors':('compare compute','pose object-gt',''),'relative_errors':('compare compute','relative-pose object-gt',''),
'summed_wrench':('compute','contact-load torque',''),
'hand_actuator_names':('read','actuator hand finger wrist',''),
'guide_grip':('adjust fit','material-point control finger wrist','grip hold'),
'guide_relative_grip':('adjust fit','relative-pose material-point control wrist','grip hold'),
'gt_material_correction':('adjust fit','object-gt material-point hand wrist control',''),
'point_jacobian_correction':('compute adjust','jacobian material-point actuator control',''),
'solve':('fit compute','material-point wrist finger ik',''),
'wrist_residual_translation':('adjust','wrist pose control',''),
'compose_anchor_edits':('build','control continuity',''),
'original_hand_track':('read','hand-gt hand',''),
'native_relation_track':('compare','hand-gt relative-pose reference',''),
'guide_tracking_delta':('compute compare','hand-gt tracking wrist',''),
'fit_guide_material':('fit adjust','material-point hand-gt hand finger control','grip hold'),
'source_wrench':('compute analyze','object-gt contact-load torque inertia gravity acceleration mass',''),
'nearest_material_surface':('compute read','material-point geometry normal',''),
'residual_wrench':('compute fit','contact-load torque friction normal',''),
'reference_commands':('read','actuator reference control',''),
'load_compiled_state':('read','initial-state',''),'equality_evidence':('inspect','initial-state',''),
'write_applied_edits':('build','control',''),'write_control_edits':('build','control',''),
'write_waypoint_control_edits':('build','control',''),'canonical_control_targets':('convert','control',''),
'audit':('inspect analyze','continuity control velocity',''),'kinematic':('inspect','continuity reference',''),
}
PRELUDE={
 'source-window-geometry':('measure inspect compute','source-clock geometry clearance collision object-gt',''),
 'task-scene-physics':('measure inspect execute','initial-state support stability',''),
 'carrier-payload-response':('measure execute','motion stability relative-pose','transfer'),
 'source-hand-clearance':('measure inspect','clearance hand geometry source-clock',''),
 'material-interface':('measure execute inspect','material-point contact-load torque friction',''),
 'source-support-access':('measure inspect','support motion clearance geometry hand','support'),
 'source-reset-fidelity':('inspect compare','initial-state pose object-gt','')}
def unpack(triple):
    return [(k,w)for k,line in zip(('work-kind','subject','operation-element'),triple)for w in line.split()]

def tags(pairs,limit=policy.MAX_TAGS):
    found={};order=[]
    for key,value in pairs:
        if not key or not value:continue
        k,v=lang.typed(policy.facet(key),policy.slug(value))
        v=policy.term(k,v)
        if v in policy.INVALID or not v:continue
        if (k,v)not in found:order.append((k,v));found[k,v]=dict(facet=k,value=v)
    return [found[k]for k in order[:limit]]
def pairs(items):
    return [(t['facet'],t['value'])for t in items]
def canonical(pairs0):
    return [':'.join(p)for p in pairs(tags(pairs0))]
def split(tags0):
    return [tuple(t.split(':',1))for t in tags0]
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def display_key(row):
    origin=row.get('origin')or{}
    uid=policy.uid_of(origin)
    if uid and origin.get('input_mode')!='weak':
        return digest([origin.get('stage')or ROLE,origin.get('input_mode'),origin.get('embodiment'),DISPLAY[uid]])[:24]
    return origin.get('family_key')or row['id'].split(':')[-1]

def guide_tags(task,origin,extra=()):
    """A guide describes the use conditions, not an inventory of incidental attempts."""
    given=policy.normalize(extra,origin.get('stage'),origin.get('input_mode')) if extra else []
    uid=policy.uid_of(origin)if origin.get('input_mode')!='weak'else None
    set0=policy.scoped(task.get('tags')or[],origin,legacy=True,notes=task.get('title',''))
    ordered=[]
    for dim in policy.MANDATORY:
        if not any(g['facet']==dim for g in given):ordered+=next(([t]for t in set0 if t['facet']==dim),[])
    key=[('task-class',TASK_NAMES[uid])] if uid else []
    chosen=[x for x in set0 if x['facet'] in ('operation-direction','primary-object','secondary-object','functional-relation','technique','grasp','wrist','hand-coordination','support','tool','receiver')]
    base=pairs(ordered)+pairs(given)+key+pairs(chosen)+pairs(set0)
    keep={(x['facet'],x['value']):x for x in [*set0,*given]}
    return [keep.get((t['facet'],t['value']),t)for t in tags(base)]

# Index only observed names and unambiguous code references. A callee in a script
# describes what the code can do, not evidence that this execution took a branch.
PATTERNS=(
 (r'\b(?:mj_forward|mj_kinematics|mj_fwdPosition)\b','compute','fk'),
 (r'\b(?:mj_geomDistance|full_clearance|measure_window)\b','measure compute','geometry clearance'),
 (r'\b(?:mj_jac\w*|material_jacobian)\b','compute','jacobian'),
 (r'\b(?:mj_contactForce|contact_series|wrench_world_com)\b','measure','contact contact-load'),
 (r'\b(?:mj_step|mj_step1|mj_step2)\b','execute compute','motion'),
 (r'\b(?:mj_objectVelocity|cvel)\b','compute','velocity'),
 (r'\b(?:np|numpy)\.linalg\.|\.as_rotvec\(|\b(?:least_squares|lsq_linear|slerp)\(','compute',''),
 (r'\b(?:xipos|subtree_com)\b','read','center-of-mass'),(r'\b(?:body_mass|subtree_mass)\b','read','mass'),
 (r'\b(?:geom_friction|dof_frictionloss)\b','read','friction'),
 (r'\bbody_inertia\b','read','inertia'), (r'\.opt\.gravity\b','read','gravity'),
 (r'\b(?:np|numpy)\.load\(','read',''),(r'\b(?:mj_name2id|geom_bodyid)\b','read','geometry'),
 (r'\b(?:original_native_reference|original_hand_track)\b','read','reference'),
 (r'\b(?:object_gt|target_gt|source_gt|source_object_poses)\b','read','object-gt'),
 (r'\b(?:contact_force|contact_forces|load_n|force_N|normal_force|contact_load|load_N|wrench|force_world)\b','read','contact-load'),
 (r'\b(?:contact_events|contacts|contact_geom|contact_frames)\b','read','contact'),
 (r'\b(?:write_control_edits|write_applied_edits|write_waypoint_control_edits)\(','build','control'),
 (r'\b(?:Renderer|render_rgb)\(','observe','camera'))
PATTERNS=tuple((re.compile(r),k,v)for r,k,v in PATTERNS)

def semantics(spec):
    if not spec:return [],[]
    from .library_program import entry_sources
    q=spec['request'];text='\n'.join(v.decode('utf-8','replace')[:65536]for k,v in entry_sources(spec).items() if k.endswith('.py'))
    # Remove comments before looking for capability names.
    text=re.sub(r'(?m)^\s*#.*$','',text)
    pairs0=[];helpers=[]
    if q.get('control_output'):pairs0+=unpack(('build','control',''))
    if 'reference.npz'in (q.get('declared_outputs')or()):pairs0+=unpack(('build','reference',''))
    if 'agent_retarget' in text:
        for name in re.findall(r'(?<!\w)([A-Za-z][A-Za-z_0-9]*)\s*\(',text):
            if name in FUNCTIONS and name not in ('audit','kinematic','solve') and name not in helpers:
                helpers.append(name)
                # Possession of a replay does not mean the caller evaluates all of its fields.
                if name in ('recorded_probe','recorded_draft'):
                    pairs0+=unpack(('read',name.split('_')[-1],''))
                elif name=='sim_frame':pairs0+=unpack(('read','pose',''))
                else:pairs0+=unpack(FUNCTIONS[name])
    for rx,k,v in PATTERNS:
        if rx.search(text):pairs0+=unpack((k,v,''))
    if (q.get('installed_prelude_check')or{}).get('entry')=='source_node_pair.py':
        pairs0+=unpack(PRELUDE['source-window-geometry'])
    return pairs0,helpers
def method_features(title,description,spec=None,explicit=(),*,condition=None):
    labels=pairs(policy.normalize(explicit))
    safe=set(('work-kind','subject','operation-element','wrist','grasp','technique','hand-coordination','failure','object-name','object-type'))
    # Do not copy every task verb onto the code of a single operation.
    cap=[]
    for phrase in (title,condition or '',description):
        if not phrase:continue
        if condition is not None:
            # "Scale the kernel" and "whole-hand clearance" are not a
            # weighing scale and a whole-palm grasp. Keep owner labels literal.
            phrase=re.sub(r'\bscale\s+(?:the\s+)?(?:gaussian|smoothing|widths?|kernel|steps?|factors?|offsets?|corrections?|weights?|velocities|distances?|to|by|with|according to)\b',' ',phrase,flags=re.I)
            phrase=re.sub(r'\bwhole[\s_-]+hand(?=[\s_-]+(?:contacts?|penetration|distance|clearance|checks?|collision\w*|sweeps?|geometry|gaps?))','hand',phrase,flags=re.I)
        for k,val in lang.method_concepts(phrase):
            if k not in safe:continue
            if k=='operation-element' and val in ('unscrew','tighten','extract','insert','close','open') and (k,val)in lang.concepts(phrase,negative=True):continue
            cap.append((k,val))
        if condition is not None and re.search(r'\b(?:smooth(?:ing|ed)?|continuity|tapered filtering|jerk|alternating (?:joint|finger) motion)\b|平滑|突跳|抖动|连续性',phrase,re.I):
            cap.append(('subject','continuity'))
    if condition is not None:
        if any(k=='subject' and v in {'thumb','index-finger','middle-finger','ring-finger','little-finger'} for k,v in [*labels,*cap]):
            cap.insert(0,('subject','finger'))
        # Preserve the method's primary function even when surrounding prose
        # already fills the label budget.
    computed,helpers=semantics(spec)
    if condition is not None:
        principal=next((x for x in computed if x[0]=='work-kind'),None)
        if principal:cap.insert(0,principal)
    if not any(k=='work-kind'for k,v in labels+cap+computed):
        computed.append(('work-kind','execute'if spec else 'procedure'))
    all_terms=labels+cap+computed
    if condition is not None and not any(k=='work-kind' for k,_ in all_terms[:policy.MAX_TAGS]):
        all_terms.insert(0,next(x for x in all_terms if x[0]=='work-kind'))
    return canonical(all_terms),helpers

def signature(spec):
    """Script implementation plus invocation shape. Do not merge different literals."""
    q=spec['request']
    def value(arg):
        if arg.startswith('/inputs/'):
            return re.sub(r'(?<=_)(([0-9a-f]{20,64})(?=_|$))','{selected}',arg)
        return arg
    return digest([ROLE,{k:hashlib.sha256(v).hexdigest()for k,v in spec['files'].items()},
                   [value(arg)for arg in spec['argv']],q.get('control_output'),q.get('declared_outputs') or [],
                   (q.get('installed_prelude_check')or{}).get('entry')])
_SCENE_MEMBERS=('model.mjb','INITIALIZATION.npz','BINDINGS.json','reference.npz')
def mount_digests(records,*,live=False):
    """Only metadata already in the bench or the tested immutable request. Never discover files here."""
    bundles={}
    for handle,meta in (records or {}).items():
        if not isinstance(handle,str) or not handle.endswith(_SCENE_MEMBERS):continue
        if isinstance(meta,(list,tuple)) and len(meta)==2:meta=meta[1]
        signature=meta.get('sha256') if isinstance(meta,dict) else None
        if not isinstance(signature,str) or not re.fullmatch('[0-9a-f]{64}',signature):
            if not live:continue
            signature=None
        for name in _SCENE_MEMBERS:
            if handle.endswith(name):
                prefix=handle[:-len(name)]
                if not prefix or prefix.endswith('_'):bundles.setdefault(prefix,{})[name]=signature
                break
    if live:return bundles
    return {k:v for k,v in bundles.items() if 'model.mjb' in v}

def tested_binding(q):
    groups=mount_digests(q.get('inputs'))
    parent=q.get('control_parent')or{}
    if parent.get('model_handle'):
        key=parent['model_handle'].removesuffix('model.mjb')
        if key in groups and groups[key]['model.mjb']==parent.get('model_sha256'):
            return groups[key]
        return
    scene=q.get('scene_handle')
    if scene:
        chosen=[groups[p]for p in ('','candidate_'+scene+'_') if p in groups]
    else:chosen=list(groups.values())
    if chosen and all(v==chosen[0]for v in chosen):return chosen[0]


def complete_binding_pairs(methods, inputs_for, *, one_owner=False):
    """At publication only. Confirm split aliases against a different tested
    job of the same case. No files discovered, no replay or parent inferred.
    The caller supplies only the already verified request input records.
    """
    witnesses={}
    updates={}
    def scope(row):
        cases=tuple(row.get('cases') or ())
        if one_owner:return True
        if len(cases)==1 and cases[0]:return cases[0]
    def valid(row):
        return (row.get('job') and row.get('kind')=='script' and scope(row)
                and not row.get('negative') and not row.get('superseded_only')
                and row.get('quality')!='reference')
    def verified(digest):
        return isinstance(digest,str) and re.fullmatch('[a-f0-9]{64}',digest)
    for row in methods:
        if not valid(row):continue
        pair=row.get('tested_binding')or{}
        model=pair.get('model.mjb');table=pair.get('BINDINGS.json')
        if verified(model) and verified(table):
            group=witnesses.setdefault((scope(row),model),{})
            group.setdefault(table,set()).add(row['job'])
    for row in methods:
        tested=row.get('tested_binding')or{}
        if not valid(row) or 'BINDINGS.json' in tested:continue
        groups=mount_digests(inputs_for(row),live=True)
        models={m['model.mjb'] for m in groups.values() if 'model.mjb' in m}
        tables={m['BINDINGS.json'] for m in groups.values() if 'BINDINGS.json' in m}
        if len(models)!=1 or len(tables)!=1:continue
        model=next(iter(models));table=next(iter(tables))
        if not verified(model) or not verified(table) or tested.get('model.mjb',model)!=model:continue
        prior=witnesses.get((scope(row),model),{})
        if set(prior)!={table} or not (others:=prior[table]-{row['job']}):continue
        # This is object identity only. Do not infer any missing reference,
        # initial state, job selection or control relationship.
        row['tested_binding']={**tested,'model.mjb':model,'BINDINGS.json':table}
        updates[row['name']]=dict(job=row['job'],source_job=min(others),model=model,table=table)
    return updates


def show_binding(row,info,mounts):
    """Describe matching mounted bytes only. No choice of candidate or transfer of old evidence."""
    tested=info.get('tested_binding')
    if not tested or not mounts or 'model.mjb'not in tested:return
    matches=[(prefix,m) for prefix,m in mounts.items() if m.get('model.mjb')==tested['model.mjb']]
    request=row.get('request') or {}
    objects=request.get('objects')
    # An unchanged model AND binding table establish the same object IDs.
    # A probe, phase or current control is never selected by this comparison.
    keys=('model.mjb','BINDINGS.json')
    if (isinstance(objects,dict) and objects and all(isinstance(v,str) and v.startswith('<') for v in objects.values())
            and all(tested.get(k) and {m[k]for m in mounts.values()if k in m}=={tested[k]} for k in keys)
            and any(all(k in m for k in keys)for _,m in matches)):
        row['same_object_ids']=list(objects)
        row['request']={k:v for k,v in request.items()if k!='objects'}
        if not row['request']:row.pop('request')
        if 'select'in row:row['select']=[k for k in row['select']if k!='request.objects']
    if len(matches)!=1:return
    prefix,selected=matches[0]
    row.pop('tested_model',None)
    same=[k for k in tested if selected.get(k)==tested[k]]
    delta=[k for k in tested if k in selected and selected[k]!=tested[k]]
    info=dict(mount=prefix+'model.mjb',same_sha256=same)
    if delta:info['changed']=delta
    row['tested_inputs']=info

def describe(name,spec,*,title='',use='',limit='',scope='case',tags=(),tool=None,condition=None):
    q=spec['request']if spec else {}
    title=title or q.get('reason') or name
    use=use or q.get('reason')or''
    display,helpers=method_features(title,use,spec,tags,condition=condition)
    disclosed=(condition.strip()+' '+use if condition and condition.strip()!=use.strip() else use)
    out=dict(name=name,title=title[:160],when=disclosed[:320],limit=limit[:240],tags=display,
             scope=scope,kind='script'if spec else 'procedure',key=signature(spec) if spec else digest([name,tool,use]))
    if tool:out.update(tool=tool)
    if helpers:out['functions']=helpers
    if spec:
        out['outputs']=q.get('declared_outputs')or[]
        out['job']=spec['receipt']['job']
        from .library_program import scene_choices
        if edits:=scene_choices(spec):
            out['scene_choices']=sorted({k for d in edits.values()for k in d})
        if (scope_binding:=tested_binding(q)):out['tested_binding']=scope_binding
        if ROLE=='reference.kinematics':
            from .library_jobs import components,single_guide
            text,_,slots,_=components(spec)
            if single_guide(q,slots,text):out['guide_from_candidate']=True
        if q.get('phase_id'):out['phase']=q['phase_id']
        if q.get('control_output'):out['control_constructor']=True
        if ROLE=='reference.native_operation':
            from .library_jobs import components,transfer
            from .library_jobs import parent_replay_aliases
            inputs=q.get('inputs',{})
            if q.get('input_aliases'):inputs=set(inputs)-set(parent_replay_aliases(q))
            out.update(evidence_inputs(inputs))
            groups=components(spec)[1]
            if 'probe' in groups and 'draft' in groups:
                from . import library_program
                if 'windows_s' in library_program.inspect(spec):
                    groups=transfer(spec,{'windows_s':[[0,1]]})[1]
            for group in ('probe','draft'):
                if group in groups:out['requires_'+group]=len(groups[group])
        if q.get('shared_code'):
            from .library_jobs import identities
            evidence=identities(q)
            if 'source_methods' in evidence:out['based_on']=evidence['source_methods']
            if evidence.get('adapted_script'):out['adapted_script']=True
    return out


FORMAT='owner-linked-methods/1'
VOCAB=digest([lang.SAME,terms.PARENTS,FUNCTIONS,PRELUDE,[(expr.pattern,k,v)for expr,k,v in PATTERNS],lang.RULES])


DRAFT=('execution.npz','response.npz','EXECUTION.json','protocol.json','model.mjb')
REPLAY=('execution.npz','EXECUTION.json','OPERATION_CONTACTS.json','CONTACTS.json','protocol.json')
def evidence_inputs(inputs):
    """Use in library_facets.describe after resolving any explicit retiming of the command."""
    names=set(inputs)
    out={}
    if any('draft_'+suffix in names for suffix in DRAFT):out['requires_current_draft']=True
    if any('retained_draft_'+suffix in names for suffix in DRAFT):out['requires_retained_draft']=True
    if out:out['requires_draft']=1
    if any('actual_'+suffix in names for suffix in REPLAY):out['requires_replay']=True
    if (any('parent_actual_'+suffix in names for suffix in REPLAY)
        or names.intersection(('parent_execution.npz','parent_EXECUTION.json'))):
        out['requires_parent_replay']=True
    return out

def template_inputs(q):
    """Use qualified method metadata. Do not treat merely having an arbitrary JSON output as control."""
    outputs=q.get('declared_outputs',())
    out=dict(control_constructor=True) if 'control_edits.json'in outputs else {}
    selectors={s for s in q.get('example_argv',())if isinstance(s,str)and s.startswith('<current sealed ')}
    if selectors.intersection(('<current sealed poses.npz mount path>','<current sealed result.json mount path>')):
        out['requires_probe']=1
    return out

