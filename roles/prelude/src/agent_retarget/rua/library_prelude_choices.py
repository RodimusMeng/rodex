"""Project a caller's selected Prelude scene into editable, stage-local method cards."""
from functools import lru_cache
import ast
import json
import math
import re

from .program import ToolFeedbackError

SCENE_HANDLE = re.compile(r'(?:scene_[0-9]+|native_(?:scene|physics)_[0-9a-f]{20}|source_scene)')
_MODEL_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.@-]{0,119}')
_KINDS = ('body', 'geom', 'joint', 'site')


def scene_handle(value):
    return value if isinstance(value,str) and SCENE_HANDLE.fullmatch(value) else None


@lru_cache(maxsize=128)
def _lookups(raw):
    """Only literal calls on a model loaded in the script. Never execute Library code here."""
    try:
        text=raw.decode()
        tree=ast.parse(text)
    except (SyntaxError,ValueError,RecursionError,OverflowError):
        return ()
    models=set()
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
        fn=getattr(node.value,'func',None)
        if isinstance(fn,ast.Attribute) and fn.attr=='from_binary_path' and (
                getattr(fn.value,'attr',None)=='MjModel' or getattr(fn.value,'id',None)=='MjModel'):
            models.add(node.targets[0].id)
    # A rebound model variable or similarly named function argument is
    # ambiguous. Leave those scripts to the original exact-edit interface.
    if not models:return ()
    stores=[node.id for node in ast.walk(tree) if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Store)]
    arguments={node.arg for node in ast.walk(tree) if isinstance(node,ast.arg)}
    models={name for name in models if stores.count(name)==1 and name not in arguments}
    lines=raw.split(b'\n')
    entries=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or node.keywords or len(node.args)!=1:continue
        fn=node.func;arg=node.args[0]
        if (not isinstance(fn,ast.Attribute) or fn.attr not in _KINDS or
                not isinstance(fn.value,ast.Name) or fn.value.id not in models or
                not isinstance(arg,ast.Constant) or not isinstance(arg.value,str) or
                not _MODEL_NAME.fullmatch(arg.value) or node.lineno!=node.end_lineno):continue
        token=lines[node.lineno-1][node.col_offset:node.end_col_offset]
        entries.append((fn.attr+':'+arg.value,token.decode(),fn.value.id+'.'+fn.attr))
    return tuple(entries)


def model_slots(spec):
    """Retain only unique names and exact source spans supported by request.edits."""
    if spec.get('stage') not in (None,'reference.scene_completion') or spec['request'].get('installed_prelude_check'):
        return {}
    from .library_jobs import single_source
    found={}
    for path,raw in single_source(spec)['files'].items():
        if not path.endswith('.py') or len(raw)>65536 or b'from_binary_path' not in raw:continue
        for key,token,fn in _lookups(raw):
            if key in found or raw.count(token.encode())!=1:found[key]=None
            else:found[key]=(path,token,fn)
    return {k:t for k,t in found.items() if t}


def describe_names(card,spec,*,brief=False,arguments=None):
    from . import library_prelude_roles as roles
    roles.offer(card,spec)
    if arguments is not None:roles.project(card,arguments)
    slots=model_slots(spec)
    if slots:
        # Optional role replacements are separate from required parameters. A scene
        # can still use the original spellings, or its owner can edit the full code.
        keys=list(slots)
        card['model_names']=keys[:4] if brief else keys
        card['rename']='Optional request.objects maps each listed key to the current name for the same role.'
        if not brief:card['rename_example']={'objects':{key:'<current '+key.split(':')[0]+' name>' for key in keys}}
        if brief and len(keys)>4:card['other_model_names']=len(keys)-4


def _model_keys(mapping):
    # A dataset ID belongs to the existing object/mesh binder, even if a body shares it.
    from .library_jobs import OBJECT
    return {k:v for k,v in mapping.items() if isinstance(k,str) and not OBJECT.fullmatch(k)}


def _resolve_names(mapping,slots):
    """Canonicalize an explicit selection, never infer a target or a physical role."""
    names={}
    for key,target in mapping.items():
        if ':' in key:
            slot=key
        else:
            matches=[s for s in slots if s.partition(':')[2]==key]
            if len(matches)!=1:
                raise ToolFeedbackError('Use one listed model_names key with its body:, geom:, joint: or site: prefix.')
            slot=matches[0]
        if slot not in slots or slot in names:
            raise ToolFeedbackError('Use a listed model_names key exactly once per role.')
        if isinstance(target,str):target=target.removeprefix(slot.partition(':')[0]+':')
        if not isinstance(target,str) or not _MODEL_NAME.fullmatch(target):
            raise ToolFeedbackError('Use one exact current name of the same model type. Other edits use request.edits.')
        names[slot]=target
    targets={(k.partition(':')[0],names.get(k,k.partition(':')[2])) for k in slots}
    if len(targets)!=len(slots):
        raise ToolFeedbackError('Use distinct current names for distinct retained roles of the same type.')
    return names


def bind_names(spec,req,argv):
    """Translate explicit model selections to normal audited edits. No global renaming."""
    replacements=req.get('objects')
    if not isinstance(replacements,dict):return
    selected=_model_keys(replacements)
    if not selected:return
    # Explicit existing workbench handles may be owner aliases. The live
    # scene provider verifies them. Only canonical handles are auto-filled.
    handle=req.get('scene_handle')
    if (not isinstance(handle,str) or not _MODEL_NAME.fullmatch(handle) or argv is not None
            or spec.get('legacy_scope')):
        raise ToolFeedbackError('Use a selected installed scene and the tested program to rebind model names.')
    slots=model_slots(spec)
    names=_resolve_names(selected,slots)
    edits=[]
    for key,new in names.items():
        if new==key.partition(':')[2]:continue
        path,token,fn=slots[key]
        # Spacing keeps even a swap distinct from a subsequent literal edit.
        edits.append(dict(script=path,old=token,new=fn+'( '+repr(new)+' )'))
    if edits:
        other=req.get('edits',[])
        if not isinstance(other,(list,tuple)):raise ToolFeedbackError('Use a list of exact source edits.')
        req['edits']=[*edits,*other]
    req['objects']={k:v for k,v in replacements.items() if k not in selected}
    if not req['objects']:req.pop('objects')


def _number(v):
    try:return type(v) in (int,float) and v>=0 and math.isfinite(v)
    except OverflowError:return False


def _window(v):
    return isinstance(v,(tuple,list)) and len(v)==2 and all(_number(t) for t in v) and v[0]<v[1]


def _names(v):
    return isinstance(v,list) and v and all(isinstance(x,str) and _MODEL_NAME.fullmatch(x) for x in v)


def _pair(v):
    return _names(v) and len(v)==2 and v[0]!=v[1]


def _valid(k,v):
    if k in ('window_s','passive_window_s','source_drive_window_s'):return _window(v)
    if k=='windows_s':return isinstance(v,list) and v and all(_window(w) for w in v)
    if k=='pairs':return isinstance(v,list) and v and all(_pair(p) for p in v)
    if k=='source_frames':return _window(v) and all(type(x) is int for x in v)
    if k in ('bearing','access') and isinstance(v,dict):
        fields={'objects'} if k=='bearing' else {'hands','geom_names'}
        time='passive_window_s' if k=='bearing' else 'window_s'
        return (set(v) in (fields|{'source_frames'},fields|{time}) and all(_valid(n,t) for n,t in v.items()))
    if k in ('objects','geom_names','source_drive_objects','watch_bodies','primary','secondary'):return _names(v) and len(v)==len(set(v))
    if k=='hands':return _names(v) and set(v)<=set(('left','right'))
    if k in ('source_time_s','goal_source_time_s'):return _number(v)
    if k in ('release_s','sample_s'):return _number(v) and v>0
    if k in ('moving_object','watch_relative_to'):return isinstance(v,str) and _MODEL_NAME.fullmatch(v)
    return False


def fill_current(card,current):
    """Fill explicit owner choices only. Object membership does not determine a pair or a time."""
    request=current.get('request',{})
    if not isinstance(request,dict):return
    def value(key):
        a=current.get(key);b=request.get(key)
        if a is not None and b is not None and a!=b:return None
        return b if a is None else a
    handle=scene_handle(value('scene_handle'))
    fields=list(card.get('select') or ())
    args=card.get('arguments') or {}
    if (not handle or (card.get('scene_handle')!=handle and
            ('scene_handle' not in fields or card.get('scene_handle'))) or
            (card.get('request') or {}).get('scene_handle') or
            args.get('scene_handle') not in (None,'<current scene_handle>',handle)):return
    card['scene_handle']=handle
    if 'scene_handle' in fields:fields.remove('scene_handle')
    if args:
        card['arguments']=dict(args,scene_handle=handle)
        if args.get('wait_s')==30 and 'wait_s'in fields:fields.remove('wait_s')
    req=dict(card.get('request') or args.get('request') or {})
    mapping=value('objects')
    if isinstance(mapping,dict) and card.get('kind','script')=='script':
        from .library_jobs import OBJECT
        slots=req.get('objects') or {}
        if isinstance(slots,dict):
            chosen={k:v for k,v in mapping.items() if isinstance(k,str) and isinstance(v,str) and
                    k in slots and OBJECT.fullmatch(k) and OBJECT.fullmatch(v)}
            if card.get('model_names'):
                keys=card['model_names']
                eligible=set(keys)
                if not card.get('other_model_names'):
                    eligible.update(k.partition(':')[2] for k in keys)
                selected={k:v for k,v in _model_keys(mapping).items() if k in eligible}
                try:chosen.update(_resolve_names(selected,keys))
                except ToolFeedbackError:pass  # Never guess a conflicting or ambiguous selection.
            if chosen and len(set(chosen.values()))==len(chosen):
                req['objects']={**slots,**chosen}
                if 'request.objects' in fields and set(slots)<=set(chosen):fields.remove('request.objects')
    mode=card.get('name','') if card.get('kind')=='installed' else card.get('calculation')
    if mode:
        nested=card.get('kind')!='installed'
        key='request.parameters' if nested else 'request'
        packet=dict(req.get('parameters') or {}) if nested else req
        explicit=value('parameters') if nested else None
        for k in packet:
            v=value(k)
            if isinstance(explicit,dict) and k in explicit:
                if v is not None and v!=explicit[k]:continue
                v=explicit[k]
            if _valid(k,v) and ('<' in repr(packet[k]) or k=='hands' or k=='sample_s'):
                packet[k]=list(v) if isinstance(v,tuple) else v
        if mode=='prelude:source-window-geometry' and not nested and 'pairs' in packet and value('pairs') is None:
            sweep={k:value(k) for k in ('primary','secondary') if value(k) is not None}
            if sweep and all(_valid(k,v) for k,v in sweep.items()):
                packet.pop('pairs')
                packet.update(sweep)
        if mode=='prelude:task-scene-physics' and not nested:
            # A source-window hold and a timed release from the delivered
            # initialization have different origins. Never turn one into the other.
            if value('source_time_s') is not None or value('snapshot') not in (None,'episode_initial_state'):
                # Do not erase an explicitly different starting state.
                packet['snapshot']='<choose snapshot or source time>'
            elif _window(value('passive_window_s')):
                packet=dict(objects=packet['objects'],passive_window_s=list(value('passive_window_s')))
            elif (value('passive_window_s') is None and _valid('release_s',value('release_s'))):
                packet=dict(objects=packet['objects'],snapshot='episode_initial_state',release_s=value('release_s'))
                if _number(value('goal_source_time_s')):packet['goal_source_time_s']=value('goal_source_time_s')
            req=packet
        if nested:req['parameters']=packet
        if key in fields and packet and '<' not in repr(packet):fields.remove(key)
    if card.get('kind')=='script' and 'role_values' in req and 'request.role_values' in fields:
        from .library_prelude_roles import valid
        if valid(value('role_values'),req['role_values']):
            req['role_values']=dict(value('role_values'))
            fields.remove('request.role_values')
    if card.get('kind')=='template' and 'role_values' in req:
        roles=value('role_values')
        if (isinstance(roles,dict) and set(roles)==set(req['role_values'])=={'objects','windows_s'}
                and _pair(roles['objects']) and _valid('windows_s',roles['windows_s'])):
            req['role_values']=dict(roles)
            if 'request' in fields:fields.remove('request')
    if req:
        card['request']=req
        if args:card['arguments']['request']=req
    card['select']=fields


def measured_names(model,bindings):
    """Reuse the model already checked by reset_comparison. Never infer a physical role."""
    tracked={}
    for row in bindings:
        name=model.body(int(row['body_id'])).name
        if name and name==row.get('body_name',name):
            tracked[row['object_id']]=name
    other=[model.body(i).name for i in range(1,model.nbody)
           if not model.body_parentid[i] and model.body(i).name and model.body(i).name not in tracked.values()]
    names=dict(body_by_object=tracked,other_roots=other[:8])
    if len(other)>8:names['other_roots_omitted']=len(other)-8
    # Give exact names only for unambiguous one-geom bodies. A mask or
    # an explicit pair is a model property, not evidence of actual contact.
    from mujoco import mjtGeom
    colliders={};visuals={}
    tracked_body={model.body(name).id:oid for oid,name in tracked.items()}
    paired={int(i) for group in (model.pair_geom1,model.pair_geom2) for i in group}
    for i,b in enumerate(model.geom_bodyid):
        if b in tracked_body and model.geom_type[i]==mjtGeom.mjGEOM_MESH and not model.geom_contype[i]:
            visuals.setdefault(tracked_body[b],[]).append(model.geom(i).name)
        if b and (i in paired or model.geom_contype[i] or model.geom_conaffinity[i]):
            colliders.setdefault(int(b),[]).append(i)
    single={model.body(b).name:model.geom(ids[0]).name for b,ids in colliders.items()
            if len(ids)==1 and model.body(b).name and model.geom(ids[0]).name}
    multiple={oid:values[:8] for oid,values in visuals.items() if len(values)>1}
    if multiple:names['visual_mesh_options_by_object']=dict(list(multiple.items())[:6])
    if single:names['sole_collision_geom_by_body']=dict(list(single.items())[:8])
    return names


def installed_arguments(request):
    """The same installed calculation and actual owner choices, without host paths.

    Keep a short, editable packet. Unverified and adapted sources stay on
    reuse_job. Never turn their output into an installed calculation.
    """
    if not request.get('installed_prelude_check') or not request.get('scene_handle'):return
    from .library_prelude_parameters import inspect,_HAND
    from .prelude_skill_library import BASIC_CHECKS
    try:info=inspect(dict(request=request,files=request.get('code',{})))
    except (TypeError,KeyError,ValueError,AttributeError,RecursionError):return
    if not info or 'prelude:'+info[0] not in BASIC_CHECKS:return
    def public(value):
        if isinstance(value,dict):
            return {k:public(v) for k,v in value.items() if k not in (*_HAND,'task_card')}
        if isinstance(value,list):return [public(v) for v in value]
        return value
    try:
        params=public(info[1])
        encoded=json.dumps(params,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    except (ValueError,TypeError,RecursionError):return
    if len(encoded.encode())<=600 and not re.search(r'"/|<',encoded):
        return dict(name='prelude:'+info[0],scene_handle=request['scene_handle'],request=params,
                    reason='Recheck the selected scene with these measurement parameters.',wait_s=30)
