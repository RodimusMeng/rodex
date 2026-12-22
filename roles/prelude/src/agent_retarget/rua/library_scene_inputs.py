"""Rebind a retained Prelude script's *logical* filenames to the selected scene(s).

A script may build names indirectly, enumerate /inputs, or use .endswith('_model.mjb').
Keep its actual interface; every target is resolved by the owner's existing scene_inputs.
No previous user's paths, bytes or claims are reused. Multiple physical scenes are
explicit roles. Only same-source canonical motion aliases can be collapsed.
"""
import re
from .program import ToolFeedbackError

_CORE=('model.mjb','INITIALIZATION.npz','BINDINGS.json')
_SCENE=(*_CORE,'ASSETS.json','SUPPORTS.json','INITIALIZATION.json','CANONICAL_SOURCE.npz')
_ID=r'[A-Za-z0-9][A-Za-z0-9_.-]*'
_KEY=re.compile(r'candidate_('+_ID+')_('+'|'.join(map(re.escape,_SCENE))+r')\Z')
def _ensure(ok,message):
    if not ok:raise ToolFeedbackError(message)

def _primary(q,aliases,roles):
    # Identify the subject of an archived comparison even when the caller
    # swaps its labels. Matching the set of handles would be insufficient.
    live=q.get('scene_handle')
    links=q.get('scene_input_map')or{}
    witnesses=set();compatible=set()
    for role in roles:
        parts=[(name,part)for name,(who,part)in aliases.items()if who==role]
        comparisons=[(name,ref)for name,part in parts for ref in (part,'compiled_'+part)
                     if part in _CORE and ref in q['inputs']]
        marked={m[1]for name,part in parts if (m:=_KEY.fullmatch(links.get(name,''))) and m[2]==part}
        points_to_live=marked=={live}if marked else role==live
        same=all(q['inputs'][name]['sha256']==q['inputs'][ref]['sha256']for name,ref in comparisons)
        if points_to_live:
            _ensure(same,'The recorded primary role disagrees with its physical input hashes.')
            witnesses.add(role)
        if same and comparisons:compatible.add(role)
    candidates=witnesses or compatible
    _ensure(len(candidates)<=1,'Ambiguous original comparison roles. Select the two actual scenes in a case command.')
    if candidates:return next(iter(candidates))
    canonical=any(n in q['inputs'] or 'compiled_'+n in q['inputs'] for n in _CORE)
    return '@stable' if roles and canonical else None

def layout(q):
    aliases={h:m.groups() for h in q.get('inputs',{}) if (m:=_KEY.fullmatch(h))}
    roles={role for role,part in aliases.values() if part!='CANONICAL_SOURCE.npz'}
    return aliases,sorted(roles),_primary(q,aliases,roles)=='@stable'

def prompt(q,opts,request):
    aliases,roles,primary=layout(q)
    if not aliases:return
    opts.setdefault('scene_handle','<current scene_handle>')
    if len(roles)>1 or primary:
        anchor=_primary(q,aliases,roles)
        request['scenes']={name:('<same as scene_handle>' if name==anchor else '<selected scene_handle for this role>')for name in roles}

def plan(q,handle,choices=None):
    """Return old mount -> selected current candidate mount, with no stored paths."""
    aliases,roles,primary=layout(q)
    if not aliases:
        _ensure(choices is None,'This method does not use multiple scenes.')
        return {}
    _ensure(isinstance(handle,str)and re.fullmatch(_ID,handle),'Choose the current scene_handle.')
    if choices is None and len(roles)<=1 and not primary:
        choices={role:handle for role in roles}
    _ensure(isinstance(choices,dict) and set(choices)==set(roles),
            'Select each scene role with request.scenes and the current scene_handle. Roles: '+', '.join(roles))
    _ensure(all(isinstance(v,str) and re.fullmatch(_ID,v) for v in choices.values()),'Use exact current scene handles.')
    _ensure(len(set(choices.values()))==len(roles),'The retained comparison uses separate scenes. Choose distinct handles.')
    if roles:
        anchor=_primary(q,aliases,roles)
        if anchor and anchor!='@stable':
            _ensure(choices[anchor]==handle,'The primary role '+anchor+' must match the selected scene_handle.')
        _ensure((handle not in choices.values()) if primary else (handle in choices.values()),
                'The primary scene must match the role selected for its original input. Other comparison roles must be distinct.')
    source_hashes={q['inputs'][h]['sha256']for h,(role,part)in aliases.items()if part=='CANONICAL_SOURCE.npz'and role not in roles}
    _ensure(len(source_hashes)<=1,'Different source motion clocks cannot be merged.')
    return {old:'candidate_'+choices.get(role,handle)+'_'+part for old,(role,part)in aliases.items()}

def prefixes(scene_map):
    return {'candidate_'+_KEY.fullmatch(name)[1]+'_' for name in scene_map}

def repeat(q,handle):
    """An explicit successor replaces only the previously selected primary."""
    old=q.get('scene_handle')
    if not old or not q.get('scene_input_map'):return {}
    aliases,roles,_=layout(q)
    requested={}
    for name,(role,part)in aliases.items():
        if role not in roles:continue
        target=_KEY.fullmatch(q['scene_input_map'].get(name,''))
        _ensure(target and target[2]==part,'The retained scene input map is inconsistent.')
        selected=handle if target[1]==old else target[1]
        _ensure(requested.setdefault(role,selected)==selected,'Conflicting retained scenes for one input role.')
    return plan(q,handle,requested)

def bind(bench,handle,primary,aliases,required):
    """Never resolve two original candidates to one model by matching a basename."""
    if not aliases:return {}
    scenes={handle:primary};out={}
    card=primary['task_card.json']['sha256']
    for name,target in aliases.items():
        left=_KEY.fullmatch(name);right=_KEY.fullmatch(target)
        _ensure(left and right and left[2]==right[2],'Invalid candidate name or mismatched file kind.')
        scene,part=right.groups()
        if scene not in scenes:
            item=bench.scene_inputs(scene)
            _ensure(item and all(k in item for k in (*_CORE,'task_card.json')) and item['task_card.json']['sha256']==card,
                    'Compare only verified scenes from the same source card.')
            scenes[scene]=item
        chosen=scenes[scene]
        _ensure(part in chosen,'Selected scene has no sealed '+part+'.')
        ref=chosen[part]
        _ensure(name not in required or ref['sha256']==required[name],'The selected scene conflicts with a pinned alias.')
        out[name]=ref
    return out


# The source adapter exports object_{ordinal}_{sanitized-id}.obj. The ordinal
# belongs to the current source; it does not identify an object across cases.
_MESH=re.compile(r'object_\d{3,}_(O[0-9]+_[0-9]+_[0-9]+|[OCS][0-9]{5})\.obj\Z')
_MESH_OBJECT=re.compile(r'(?:O[0-9]+@[0-9]+@[0-9]+|[OCS][0-9]{5})\Z')
def mesh_roles(q):
    roles={}
    for name,meta in q.get('inputs',{}).items():
        m=_MESH.fullmatch(name)
        if not m:continue
        # After a reuse the archived filename stays the same but the actual
        # object selected by its owner is sealed alongside the input digest.
        chosen=meta.get('mesh_object_id',m[1].replace('_','@'))
        _ensure(isinstance(chosen,str)and _MESH_OBJECT.fullmatch(chosen),'Invalid retained source mesh object ID.')
        roles[name]=chosen
    return roles

def object_roles(q,text,pattern):
    roles=mesh_roles(q)
    for name in roles:text=text.replace(name,'')
    return sorted(set(pattern.findall(text))|set(roles.values()))

def mesh_request(q,mapping):
    roles=mesh_roles(q)
    selected={alias:mapping.get(name,name)for alias,name in roles.items()}
    _ensure(all(isinstance(name,str) and _MESH_OBJECT.fullmatch(name)for name in selected.values()),
            'Use a current source object ID for each required mesh.')
    _ensure(len(set(selected.values()))==len(selected),
            'Different retained mesh roles must be different current source objects.')
    return selected

def bind_meshes(available,selected):
    """Bind at the normal workbench snapshot, before any code is executed."""
    # Use the original lookup map for all roles even if two were exchanged.
    targets={}
    for key in available:
        if m:=_MESH.fullmatch(key):
            targets.setdefault(m[1].replace('_','@'),[]).append(key)
    bound=dict(available)
    for alias,object_id in selected.items():
        _ensure(_MESH.fullmatch(alias)and _MESH_OBJECT.fullmatch(object_id),
                'Invalid source mesh role or current object ID.')
        choices=targets.get(object_id,())
        _ensure(len(choices)==1,'Choose one unambiguous current source mesh for '+object_id+' using request.objects.')
        name=choices[0]
        path,meta=available[name]
        meta=dict(meta or {})
        if 'sha256' not in meta:
            from .case_workbench import file_hash
            meta['sha256']=file_hash(path)
        _ensure(not meta.get('origin_job')and not meta.get('evidence_handle'),
                'A prior job or image cannot replace a source object mesh.')
        bound[alias]=(path,dict(meta,mesh_object_id=object_id,mesh_selected_handle=name))
    return bound

