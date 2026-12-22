"""Map the caller's object IDs to the current scene in selected archived programs.

A source edit, including one emitted here, remains an adapted case script.
Resolve against the mounted BINDINGS at execution so a scene revision cannot
silently reuse the preceding compiled body's numeric address.
"""
import hashlib
import math

# These source files predate named templates. Scripts with different bytes
# keep their ordinary editing interface, even if a title or filename matches.
_PASSAGE='b7fa850a4d51fd47452ee44d9eea2e9f1705c6c4263475726c134055266ccbb8'
_SECTION='9bf66bd62b8bf1085205385472664b3cb02213424ab8173781be0df8f8a4aa46'
_LOAD='79edc588e2a9229fc5cc2c2dcdbfd83bc20feba734be136e2256a643bc97accc'
_METHODS={_PASSAGE,_SECTION,_LOAD}


def _entry(spec):
    if (not spec or spec.get('legacy_scope') or spec.get('stage') not in (None,'reference.scene_completion')
            or len(spec.get('files',{}))!=1):return None
    name,source=next(iter(spec['files'].items()))
    if (spec.get('argv')!=['python','/code/'+name] or
            not {'model.mjb','BINDINGS.json'}<=set(spec['request'].get('inputs',{}))):return None
    if not isinstance(source,bytes) or len(source)>65536:return None
    signature=hashlib.sha256(source).hexdigest()
    if signature in _METHODS:return signature,name


def offer(card,spec):
    source=(spec or {}).get('files',{}).get('paired_face_trials.py')
    if (isinstance(source,bytes) and (spec.get('argv') or [])[:2]==['python','/code/paired_face_trials.py']
            and hashlib.sha256(source).hexdigest()==_CONNECTOR):
        card['adapt']=('Temporary connector boxes at source reset. For delivered retention use '
                       'prelude:task-scene-physics with objects=[plug,base] and release_s. '
                       'For a box hypothesis match plug mesh, upper and lower socket geoms in that order.')
        return
    entry=_entry(spec)
    if not entry:return
    key,_=entry
    if key==_LOAD:
        # This output asserts an old source relation and frame. Replacing the
        # IDs alone would leave the wrong claim on a different case.
        card['adapt']=('Old bodies 2/1, 5.59 s, +72 mm tip, R4 at frame 144. For another initial hold '
                       'use prelude:task-scene-physics with objects, snapshot="episode_initial_state", release_s.')
        return
    if key==_PASSAGE:
        card['role_values']=dict(vessels=['<free vessel object ID>'],receiver='<rack ID>')
        use='Free vessels, one support. Original axis sweep 0–140 mm at 2 mm steps.'
    else:
        card['role_values']=dict(vessel='<vessel object ID>',receiver='<rack ID>',
                                 source_frames=['<RGB frame>'],section_z_m='<world height in metres>')
        use='Tube section in rack frame at chosen RGB frames. Default half_width_m=0.006.'
    card['adapt']=(use+' Set request.role_values from body_by_object. For multiple visual meshes '
                   'choose visual_by_object={object_id: mesh geom name}. Other edits remain available.')


def project(card,arguments):
    template=card.get('role_values')
    if not template:return
    request=dict(arguments.get('request') or {})
    request.pop('objects',None)
    request['role_values']=dict(template)
    arguments['request']=request
    if card is arguments:
        fields=[k for k in card.get('select',()) if k not in ('request.objects','request.role_values')]
        card['select']=[*fields,'request.role_values']
        card.pop('role_values')


def _number(v):
    try:return type(v) in (int,float) and math.isfinite(v)
    except OverflowError:return False


def valid(roles,template):
    from .library_jobs import OBJECT
    if not isinstance(roles,dict) or not isinstance(template,dict):return False
    section='vessel' in template
    required={'receiver','vessel','source_frames','section_z_m'} if section else {'receiver','vessels'}
    if set(template)!=required or not required<=roles.keys():return False
    if roles.keys()-required-({'visual_by_object','half_width_m'} if section else {'visual_by_object'}):return False
    vessels=[roles['vessel']] if section else roles['vessels']
    if not isinstance(vessels,list) or not vessels:return False
    selected=[roles['receiver'],*vessels]
    if not all(isinstance(v,str) and OBJECT.fullmatch(v) for v in selected) or len(set(selected))!=len(selected):return False
    options=roles.get('visual_by_object',{})
    if (not isinstance(options,dict) or not options.keys()<=set(vessels) or
            any(not isinstance(s,str) or not s or s.startswith('<') or '\x00'in s for s in options.values())):return False
    if section:
        frames=roles['source_frames']
        width=roles.get('half_width_m',.006)
        if (not isinstance(frames,list) or not frames or not all(type(f)is int and f>=0 for f in frames)
                or len(set(frames))!=len(frames) or not _number(roles['section_z_m'])
                or not _number(width) or width<=0):return False
    return True


def resolve_bodies(model,rows,objects,visual_by_object=None,*,free=False):
    """Return receiver body, vessel bodies and one selected visual mesh per vessel."""
    import mujoco as mj
    indices=[];visuals={}
    for oid in objects:
        matches=[row for row in rows if row.get('object_id')==oid]
        if len(matches)!=1:raise ValueError('Choose one exact BINDINGS object ID for '+oid)
        row=matches[0];index=row['body_id']
        if (type(index)is not int or not 0<index<model.nbody or
                model.body(index).name!=row['body_name'] or index in indices):
            raise ValueError('Use distinct object bodies matching the mounted model and BINDINGS.')
        indices.append(index)
        if len(indices)==1:continue
        if free and (model.body_jntnum[index]!=1 or
                     model.jnt_type[model.body_jntadr[index]]!=mj.mjtJoint.mjJNT_FREE):
            raise ValueError('Axial passage needs a free vessel body for '+oid)
        options=[i for i in range(model.ngeom) if model.geom_bodyid[i]==index and
                 model.geom_type[i]==mj.mjtGeom.mjGEOM_MESH and not model.geom_contype[i]]
        selected=(visual_by_object or {}).get(oid)
        chosen=[i for i in options if selected is None or model.geom(i).name==selected]
        if len(chosen)!=1:
            names=[model.geom(i).name for i in options][:12]
            raise ValueError('Select visual_by_object for '+oid+' from its visual mesh geoms: '+repr(names))
        visuals[index]=chosen[0]
    return indices[0],indices[1:],visuals


def _layout_fields(signature):
    return ('BINDINGS.json',) if signature==_PASSAGE else ('BINDINGS.json','task_card.json')


def retained_layout(request,selected,argv):
    """Keep the same binding rule for a pre-template command repeated on a revision."""
    if not request.get('scene_handle') or list(argv)!=request.get('argv'):return
    if len(argv)==2 and argv[0]=='python' and argv[1].startswith('/code/'):
        signature=request.get('code',{}).get(argv[1][6:],{}).get('sha256')
    elif len(argv)==3 and list(argv[:2])==['python','-c'] and len(argv[2])<=65536:
        signature=hashlib.sha256(argv[2].encode()).hexdigest()
    else:return
    if signature not in _METHODS:return
    for name in _layout_fields(signature):
        old=request.get('inputs',{}).get(name,{}).get('sha256')
        if old and old==(selected.get(name,(None,{}))[1]or{}).get('sha256'):continue
        from .program import ToolFeedbackError
        hint={_PASSAGE:'Use workbench:check-delivered-seat-axial-passage-89e2d44e480f6afd with request.role_values containing vessels and receiver.',
              _SECTION:'Use workbench:register-receiver-seat-at-both-rests-016b57537e67d495 with request.role_values containing vessel, receiver, source_frames and section_z_m.',
              _LOAD:'For an initial hold use prelude:task-scene-physics with objects, snapshot="episode_initial_state" and release_s.'}
        raise ToolFeedbackError(name+' changed. This archived program uses fixed body or frame indices. '
                                +hint[signature]+' You can also edit the original program.')


def bind(spec,request,argv,options):
    entry=_entry(spec)
    if not entry or argv is not None:return
    key,name=entry
    from .program import ToolFeedbackError
    if 'role_values' not in request or key==_LOAD:
        # Unedited numeric programs are valid against their recorded body
        # layout. Explicit custom edits retain their original interface.
        if request.get('edits'):return
        pinned=dict(options.get('expected_input_digests') or {})
        for field in _layout_fields(key):
            digest=spec['request']['inputs'][field]['sha256']
            if pinned.setdefault(field,digest)!=digest:
                raise ToolFeedbackError('The archived script refers to a different layout. Use the card bindings or edit the program.')
        options['expected_input_digests']=pinned
        return
    card={};offer(card,spec)
    roles=request.pop('role_values')
    if not request.get('scene_handle') or not valid(roles,card['role_values']):
        raise ToolFeedbackError('Choose a scene and distinct current object IDs in request.role_values: '+repr(card['role_values']))
    vessels=roles.get('vessels') or [roles['vessel']]
    receiver=roles['receiver'];chosen=roles.get('visual_by_object',{})
    ids=[receiver,*vessels]
    if key==_SECTION:
        mapping={'O02@0202@00001':vessels[0],'O02@0204@00001':receiver}
        if request.get('objects') and request['objects']!=mapping:
            raise ToolFeedbackError('Use the same object choices, or supply only role_values.')
        request['objects']=mapping
    elif request.get('objects'):
        raise ToolFeedbackError('Supply vessel and receiver IDs only in request.role_values.')
    block=("from agent_retarget.rua.library_prelude_roles import resolve_bodies\n"
           "with open('/inputs/BINDINGS.json') as stream:\n"
           " receiver,vessels,visuals=resolve_bodies(m,json.load(stream),"+repr(ids)+','+
           repr(chosen)+',free='+str(key==_PASSAGE)+')\n')
    edits=[]
    def edit(old,new):
        edits.append(dict(script=name,old=old,new=new))
    if key==_PASSAGE:
        edit('for b in [6,7]:',block+'for b in vessels:')
        edit('g=next(i for i in range(m.ngeom) if m.geom_bodyid[i]==b and m.geom_dataid[i]>=0 and not m.geom_contype[i])',
             'g=visuals[b]')
        edit('=={3,b}','=={receiver,b}')
    else:
        edit('for row in rows:',block+'tube_body,=vessels\nfor row in rows:')
        edit('[0,953]',repr(roles['source_frames']))
        edit('g=next(i for i in range(m.ngeom) if m.geom_bodyid[i]==2 and m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH and not m.geom_contype[i])',
             'g=visuals[tube_body]')
        edit('d.xpos[2]','d.xpos[tube_body]')
        edit('d.xmat[2]','d.xmat[tube_body]')
        z=repr(roles['section_z_m']);width=repr(roles.get('half_width_m',.006))
        edit('abs(v[:,2]-.078)<.006','abs(v[:,2]-('+z+'))<'+width)
        edit("'shaft_at_world_z_0.078_m':None","'shaft_at_world_z_"+z+"_m':None")
        edit("out['shaft_at_world_z_0.078_m']","out['shaft_at_world_z_"+z+"_m']")
    custom=request.get('edits',[])
    if not isinstance(custom,(list,tuple)):raise ToolFeedbackError('Use a list of exact script edits.')
    request['edits']=[*edits,*custom]


_CONNECTOR='aa11af295a253e5f73b32052044a276ff8d33a925a4a42c2cd12e10458990282'


def connector(shared):
    row=shared.get('paired_face_trials.py') or {}
    return row.get('source_sha256',row.get('sha256'))==_CONNECTOR


def check_connector(argv,scripts,shared,retained):
    """A matching geom name on another body is not the archived plug.

    Check only the known entry and its surviving literal role assignments.
    Other programs and independently rewritten lookups keep their own ABI.
    """
    name='paired_face_trials.py'
    if not connector(shared) or argv[:2]!=['python','/code/'+name] or len(argv)!=5:return
    import ast
    import json
    from .program import ToolFeedbackError

    raw=scripts[name].read_bytes()
    if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=shared[name]['sha256']:return
    try:
        args=[retained[x.removeprefix('/inputs/')][0] for x in argv[2:]]
        assigns={node.targets[0].id:node.value for node in ast.parse(raw).body
                 if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)}
        # Strict syntax excludes unrelated user changes and preserves custom code.
        def literal(expr):
            return expr.value if isinstance(expr,ast.Constant) and isinstance(expr.value,str) else None
        if (ast.unparse(assigns['u'])!='ids[usb]' or not isinstance(assigns['b'],ast.Subscript)
                or ast.unparse(assigns['b'].value)!='ids'):return
        ids=[literal(assigns['usb']),literal(assigns['b'].slice)]
        geoms=[]
        for key in ('plug','upper','lower'):
            token=assigns[key]
            if (not isinstance(token,ast.Attribute) or token.attr!='id' or
                    not isinstance(token.value,ast.Call) or ast.unparse(token.value.func)!='m.geom'
                    or len(token.value.args)!=1):return
            geoms.append(literal(token.value.args[0]))
        if not all([*ids,*geoms]):return
    except (SyntaxError,ValueError,AttributeError,TypeError,KeyError,RecursionError):return
    import mujoco as mj
    model=mj.MjModel.from_binary_path(str(args[0]))
    rows=json.loads(args[2].read_bytes())
    owners=[]
    for oid in ids:
        records=[r for r in rows if r['object_id']==oid]
        if len(records)!=1 or model.body(records[0]['body_id']).name!=records[0]['body_name']:
            raise ToolFeedbackError('Choose the actual plug and base object IDs from this scene BINDINGS.')
        owners.append(records[0]['body_id'])
    plug,base=owners
    actual=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,g) for g in geoms]
    if (len(set(actual))==3 and plug!=base and min(actual)>=0
            and list(model.geom_bodyid[actual])==[plug,base,base]
            and model.geom_type[actual[0]]==mj.mjtGeom.mjGEOM_MESH):return

    # For an invalid archived binding, show named alternatives in the same
    # error. A single forward evaluation uses the script's own source reset.
    from .native_initial_boundary import load_compiled_state
    d=load_compiled_state(model,args[1],'source_initial_state')
    mj.mj_fwdPosition(model,d)
    hits={int(i) for c in d.contact if set(model.geom_bodyid[c.geom])==set(owners) for i in c.geom}
    def names(body,mesh):
        pool=[i for i in range(model.ngeom) if model.geom_bodyid[i]==body and model.geom(i).name
              and (not mesh or model.geom_type[i]==mj.mjtGeom.mjGEOM_MESH)
              and (i in hits or model.geom_contype[i] or model.geom_conaffinity[i])]
        return [model.geom(i).name for i in pool if i in hits][:10] or [model.geom(i).name for i in pool[:10]]
    found=[model.body(model.geom_bodyid[i]).name if i>=0 else None for i in actual]
    raise ToolFeedbackError('Temporary box experiment needs a mesh on the plug and two distinct base geoms. '
        'Selected owners (plug, upper, lower) '+repr(found)+'. '
        'For delivered retention use prelude:task-scene-physics with objects='+repr(ids)+
        ', snapshot="episode_initial_state", release_s=duration_s. For the box experiment set request.objects '
        'keys geom:obj_0_0 (plug), geom:mechanism_0_author_0_collision_0 (upper), '
        'geom:mechanism_0_author_0_collision_4 (lower). Source contact names when available, else colliders. '
        'Plug '+repr(names(plug,True))+', base '+repr(names(base,False))+'.')
