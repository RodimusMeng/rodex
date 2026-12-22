"""Transferring one installed Prelude calculation to another scene.

The original argv stays in the immutable request. A fresh call replaces the
entire semantic packet, never recursively filling choices from an old target.
Only deterministic, current-scene mount names are injected. No extra calls.
"""
import json
from .program import ToolFeedbackError

_FILES=('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json','prelude_source_motion.npz')
_DRIVER=('source_node_pair.py','task_scene_probe.py')
_HAND=dict(source_hand_geometry='/inputs/prelude_source_hand_geometry.npz',
           source_hand_clock='/inputs/prelude_source_hand_clock.npz')
_CARD='/inputs/task_card.json'

def _mode(entry,p):
    if entry=='source_node_pair.py':return 'source-window-geometry'
    if 'bearing'in p and 'access'in p:return 'source-support-access'
    if 'source_hand_geometry'in p:return 'source-hand-clearance'
    if p.get('reset_only'):return 'source-reset-fidelity'
    if p.get('material_site'):return 'material-interface'
    if p.get('source_drive_objects'):return 'carrier-payload-response'
    return 'task-scene-physics'

def inspect(spec):
    if not spec:return None
    q=spec['request']
    if len(q.get('argv')or())in (6,8):
        from .library_scene_templates import bearing_args
        if a:=bearing_args(q):
            return 'bearing-windows',dict(objects=['<tracked_id>','<support_id>'],
                     windows_s=[['<start_s>','<end_s>']],**({'sample_s':'<sample_s>'}if len(a)==8 else {}))
    entry=(q.get('installed_prelude_check')or{}).get('entry')
    a=q.get('argv')or()
    if len(a)!=9 or a[0]!='python' or a[2:7]!=['/inputs/'+k for k in _FILES] or a[8]!='/result/measurement.json':return None
    if not entry:
        # Preserve semantic slots for an edited entry of the same shape.
        # This grants no installed credentials to that editable code.
        entry=a[1].removeprefix('/code/')
        link=(q.get('shared_code')or{}).get(entry,{})
        if link.get('prelude_parameter_index')!=7 or link.get('sha256')!=q.get('code',{}).get(entry,{}).get('sha256'):return None
    elif (q['installed_prelude_check'].get('code_sha256')!={k:v['sha256']for k,v in q.get('code',{}).items()}):
        return None
    if entry not in _DRIVER or a[1]!='/code/'+entry or entry not in spec['files']:return None
    try:p=json.loads(a[7])
    except (ValueError,TypeError,RecursionError):return None
    if not isinstance(p,dict) or not p:return None
    return _mode(entry,p),p

def _slot(v,k=''):
    if isinstance(v,dict):
        return {key:_slot(val,key)for key,val in v.items()if key not in (*_HAND,'task_card')and val is not None}
    if isinstance(v,list):
        if k in ('window_s','passive_window_s','source_drive_window_s'):return ['<start_s>','<end_s>']
        if k=='source_frames':return ['<first RGB frame>','<last RGB frame>']
        if k in ('force_N_world','torque_Nm_world','point_local_m'):return ['<x>','<y>','<z>']
        if k=='pairs':return [['<subject id>','<reference id>']]
        if k=='hands':return ['<left or right>']
        return [_slot(v[0],k)] if v else []
    if k=='reset_only' and v is True:return True
    if k=='snapshot' and v=='episode_initial_state':return v
    return '<current '+k+'>'

def offer(info):
    mode,p=info
    if mode=='bearing-windows':return p
    row=_slot(p)
    if mode=='source-hand-clearance':row.setdefault('hands',['<left or right>'])
    if mode=='source-support-access':row['access'].setdefault('hands',['<left or right>'])
    return row

def _inject(mode,p):
    if mode=='source-hand-clearance':p.update(_HAND)
    if mode=='source-support-access':
        p['access']=dict(p['access'],**_HAND)
        p['task_card']=_CARD
    return p

def editable(info,argv):
    args=list(argv)
    if info[0]=='bearing-windows':
        values=info[1]
        args[3],args[5]=json.dumps(values['objects']),json.dumps(values['windows_s'])
        if len(args)==8:args[7]=values['sample_s']
        return args
    args[7]=json.dumps(_inject(info[0],offer(info)),separators=(',',':'))
    return args

def _expect(ok,hint):
    if not ok:raise ToolFeedbackError(hint)

def check_scene_times(request,location='request'):
    """Validate shapes before dispatch. The installed experiment owns clock coverage."""
    import math
    def scalar(v):
        if isinstance(v,bool) or not isinstance(v,(int,float,str)):return False
        try:return math.isfinite(float(v))
        except (ValueError,OverflowError):return False
    if not isinstance(request,dict):return
    def interval(k,*,instant=False):
        v=request[k]
        return (isinstance(v,(tuple,list)) and len(v)==2 and all(scalar(t) for t in v)
                and (float(v[0])<=float(v[1]) if instant else float(v[0])<float(v[1])))
    # A duration is insufficient to locate a window on the original source.
    # Keep the supplied objects and caller-selected scene when explaining fixes.
    if request.get('passive_window_s') is not None and not interval('passive_window_s'):
        v=request['passive_window_s']
        duration=repr(float(v)) if scalar(v) and float(v)>0 else '<duration seconds>'
        raise ToolFeedbackError(location+'.passive_window_s needs [start_s, end_s] on the source clock, start < end. '
            'For a hold from the delivered reset keep objects, omit passive_window_s and use '
            '{"snapshot":"episode_initial_state","release_s":'+duration+'}. '
            'For a source hold keep objects and supply both actual source times.')
    if 'release_s' in request:
        duration=request['release_s']
        if (not scalar(duration) or float(duration)<0 or
                float(duration)==0 and not request.get('source_drive_objects') and request.get('passive_window_s') is None):
            raise ToolFeedbackError(location+'.release_s is a positive duration in seconds. '
                'From the installed reset use snapshot="episode_initial_state" and release_s=duration_s. '
                'For a source interval omit release_s and use passive_window_s=[start_s,end_s].')
    for field in ('window_s','source_drive_window_s'):
        if field in request and not interval(field,instant=field=='window_s'):
            msg=location+'.'+field+' needs two ordered source times [start_s,end_s] in seconds.'
            if field=='window_s' and ('pairs' in request or 'primary' in request):
                msg+=' Source geometry uses actual source times, not a duration. For a hold from reset use prelude:task-scene-physics with objects=[subject_id,reference_id], snapshot="episode_initial_state", release_s=duration_s.'
            raise ToolFeedbackError(msg)
    for nested in ('bearing','access'):
        part=request.get(nested)
        if isinstance(part,dict):check_scene_times(part,location+'.'+nested)


def bind(spec,req,argv,kw):
    if spec.get('stage') in (None,'reference.scene_completion') and req.get('scene_handle'):
        from .library_prelude_roles import bind as bind_roles
        bind_roles(spec,req,argv,kw)
    if req.get('objects') and spec.get('stage') in (None,'reference.scene_completion'):
        from .library_prelude_choices import bind_names
        bind_names(spec,req,argv)
    info=inspect(spec)
    if info is None or argv is not None:return
    mode,archive=info
    updates=req.get('argv_updates')or{}
    if mode=='bearing-windows' and any(k in req for k in ('parameters','role_values','objects','windows_s','argv_updates')):
        _expect(not (req.get('objects') or req.get('windows_s') or ('role_values'in req and 'parameters'in req)),
                'Use current objects and windows together in request.parameters.')
        choices=req.pop('parameters',req.pop('role_values',None))
        if choices is not None:
            _expect(not updates and isinstance(choices,dict) and set(choices)==set(archive),
                    'Use all displayed parameters or explicit argument indices.')
            updates={str(idx):json.dumps(choices[field],allow_nan=False,separators=(',',':')) for idx,field in
                     ((3,'objects'),(5,'windows_s'))}
            if 'sample_s'in choices:updates['7']=str(choices['sample_s'])
            req['argv_updates']=updates
        else:
            _expect({'3','5'}<=set(updates),'Choose the two current objects and windows at argv indices 3 and 5.')
        _bearing_check(updates['3'],updates['5'],updates.get('7'))
        return
    explicit=next((k for k in updates if str(k)=='7'),None)
    key='parameters'in req
    if not key and explicit is None:
        # Legacy same-target calls retain the original measurement only when
        # selecting exactly its inputs. reuse_job handles a revised scene separately.
        q=spec['request']
        _expect(q.get('scene_handle')and req.get('scene_handle')==q['scene_handle'],
            'Choose this scene and supply request.parameters from the method card. Historical settings are only examples.')
        pinned=dict(kw.get('expected_input_digests') or {})
        for name,row in q['inputs'].items():
            _expect(pinned.setdefault(name,row['sha256'])==row['sha256'],'Provide fresh request.parameters for another scene.')
        kw['expected_input_digests']=pinned
        return
    _expect(not(key and explicit is not None),'Select request.parameters or the complete request.argv_updates[7].')
    _expect(not key or not req.get('objects'),'Set current object IDs inside request.parameters only.')
    p=req.pop('parameters') if key else updates[explicit]
    if isinstance(p,str):p=json.loads(p)
    _expect(isinstance(p,dict)and p,'Provide a complete object in request.parameters.')
    p=dict(p)
    if spec['request'].get('installed_prelude_check'):
        check_scene_times(p,'request.parameters' if key else 'argv_updates[7]')
    def clean(x):
        if isinstance(x,dict):
            for name,val in x.items():
                if name in _HAND or name=='task_card':
                    _expect(val==_HAND.get(name,_CARD),'Hand, clock and task card paths are bound by scene_handle.')
                else:clean(val)
        elif isinstance(x,list):
            for val in x:clean(val)
        elif isinstance(x,str):
            _expect(x and not x.startswith(('<','/inputs/','/code/','/result/')),'Choose current values in request.parameters.')
    clean(p)
    def timing(row,field,combined=False):
        return bool(row.get(field))or(combined and bool(row.get('source_frames')))
    def access(row,combined=False):
        return isinstance(row,dict) and row.get('geom_names') and row.get('hands') and timing(row,'window_s',combined)
    if mode=='source-window-geometry':
        _expect(timing(p,'window_s')and (p.get('pairs')or p.get('primary')or p.get('secondary')or 'window_s'in archive and
           not any(archive.get(k)for k in ('pairs','primary','secondary'))),'Choose this source window and current object pairs or primary/secondary roles.')
    elif mode=='source-hand-clearance':
        _expect(access(p),'Choose hands, geom_names and window_s for the current scene.')
    elif mode=='source-support-access':
        b=p.get('bearing')
        _expect(isinstance(b,dict)and b.get('objects') and timing(b,'passive_window_s',True) and access(p.get('access'),True),
                'Choose current bearing objects, access hands and geometry, and each source interval.')
    else:
        _expect(p.get('objects'),'Choose the current objects.')
        if mode=='material-interface':
            site=p.get('material_site')
            _expect(isinstance(site,dict) and p.get('moving_object') and site.get('point_local_m') and 'max_surface_gap_m'in site and
                (not archive.get('wrenches')or p.get('wrenches')),'Choose the current material site, moving object and applied load.')
        if mode=='carrier-payload-response':
            _expect(p.get('source_drive_objects')and p.get('source_drive_window_s'),'Choose current carrier and driving interval.')
        if archive.get('source_time_s')is not None:_expect(p.get('source_time_s')is not None,'Choose the current source_time_s.')
        if archive.get('passive_window_s')is not None:_expect(p.get('passive_window_s'),'Choose the current passive_window_s.')
    _inject(mode,p)
    _expect(not key or _mode(spec['argv'][1][6:],p)==mode,'Use the same calculation type or choose its separate installed entry.')
    req['argv_updates']={**updates,(explicit if explicit is not None else '7'):json.dumps(p,ensure_ascii=False,allow_nan=False,separators=(',',':'))}


def _bearing_check(pair,windows,sample):
    import math
    if isinstance(pair,str):pair=json.loads(pair)
    if isinstance(windows,str):windows=json.loads(windows)
    _expect(isinstance(pair,list) and len(pair)==2 and pair[0]!=pair[1] and
        all(isinstance(x,str)and x and not x.startswith('<')for x in pair),'Choose the tracked object and its support.')
    _expect(isinstance(windows,list)and windows and all(isinstance(w,list)and len(w)==2 and
        all(type(x)in (int,float)and math.isfinite(x)for x in w)and w[0]<w[1]for w in windows),
        'Choose one or more current time intervals.')
    if sample is not None:_expect(math.isfinite(float(sample))and float(sample)>0,'Set a positive sample interval.')


def retained(request,selected,argv,updates):
    """Repeat the same physical question on a revision. A different source needs a new packet."""
    if list(argv[:2])!=request['argv'][:2]:return argv
    from .library_prelude_roles import retained_layout
    retained_layout(request,selected,argv)
    spec=dict(request=request,argv=request['argv'],files=request['code'])
    current=inspect(spec)
    if not current:return argv
    if current[0]=='bearing-windows':
        if len(argv)not in (6,8)or argv[2]!='--objects' or argv[4]!='--windows-s':return argv
        track='prelude_source_motion.npz'
        if (selected.get(track,(None,{}))[1]or{}).get('sha256')!=request['inputs'][track]['sha256']:
            _expect(all(str(i)in(updates or{})or flag in(updates or{})or argv[i]!=request['argv'][i]
                        for i,flag in ((3,'--objects'),(5,'--windows-s'))),
                'Choose current --objects and --windows-s with argv_updates, or use the template card.')
        _bearing_check(argv[3],argv[5],argv[7] if len(argv)==8 else None)
        return argv
    if len(argv)!=9:return argv
    if argv[7]!=request['argv'][7] or '7'in (updates or {}):
        change={'argv_updates':{'7':argv[7]}}
        bind(spec,change,None,{})
        return [*argv[:7],change['argv_updates']['7'],*argv[8:]]
    def same(key):
        old=request['inputs'].get(key,{}).get('sha256')
        return old and key in selected and (selected[key][1]or{}).get('sha256')==old
    # An identical clock or an unchanged task description does not establish
    # that a pose track or hand registration belongs to this source.
    need=['prelude_source_motion.npz']
    need.extend(f for f in ('prelude_source_hand_clock.npz','prelude_source_hand_geometry.npz') if f in request['inputs'])
    if current[0]=='source-support-access':need.append('task_card.json')
    _expect(all(same(f)for f in need),
        'For a different source choose fresh semantic values with argv_updates={"7": JSON string}. '
        'The same-source revision may retain the original settings.')
    return argv




def _package_origin(origin,scene,expected):
    """Check the preceding Job's primary scene, including legacy and rebased aliases."""
    from .library_scene_inputs import _CORE, _KEY
    declared=origin.get('scene_handle')
    if declared is not None and declared!=scene:return False
    refs=origin.get('inputs',{})
    links=origin.get('scene_input_map') or {}
    if not isinstance(refs,dict) or not isinstance(links,dict):return False
    # A current primary can also reference secondary scenes. Older, unscoped
    # jobs must prove one complete physical scene. Do not combine different roles.
    roles={};card=False
    for mount,ref in refs.items():
        alias=_KEY.fullmatch(mount)
        if alias:
            target=links.get(mount,mount)
            key=isinstance(target,str) and _KEY.fullmatch(target)
            if not key or alias[2]!=key[2]:return False
            role,part=key.groups()
            if declared and role!=scene:continue
        else:
            role='@stable';part=mount.removeprefix('compiled_')
        if part not in (*_CORE,'task_card.json'):continue
        if not isinstance(ref,dict) or not expected.get(part) or ref.get('sha256')!=expected[part]:
            return False
        if part=='task_card.json':card=True
        else:roles.setdefault(role,set()).add(part)
    if declared:return True
    named=set(roles)-{'@stable'}
    return (len(named)<=1 and (card or scene in named)
            and any(set(_CORE)<=parts for parts in roles.values()))

class _PackageArgs(list):
    """Internal marker, never a model interface. Original hashes remain immutable."""
    def finish_package(self, expected, available, bench, scene):
        out=list(self)
        for pos,handle,name,job in self.slots:
            digest=expected.get(handle)
            _expect(digest and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),
                    'Select the sealed scene files and the matching completed delivery Job.')
            if job:
                ref=available[handle][1]or{}
                from .library_jobs import validate_cached_mount
                _expect(ref.get('origin_artifact')==name and ref.get('sha256')==digest
                        and validate_cached_mount(bench,handle,ref),
                        'Select the sealed delivery artifact with its original output name.')
                raw=(bench.job(ref['origin_job'])/'REQUEST.json').read_bytes()
                import hashlib
                origin=json.loads(raw)
                _expect(hashlib.sha256(raw).hexdigest()==ref['origin_request_sha256']
                        and _package_origin(origin,scene,expected),
                        'Select a delivery Job whose primary scene and sealed input files match this candidate.')
            out[pos]=digest
        return out

def package_arguments(request,args):
    """Only refresh a complete zip manifest after explicit scene + artifact replacement."""
    import re
    before=request.get('argv')or[]
    if (len(before)!=len(args) or len(args)<15 or len(args)%3 or
            before[:2]!=['python','-c'] or args[:3]!=before[:3]):return args
    src=before[2]
    # In a portable archive each triplet describes a source, destination and its
    # own checksum. Never rewrite arbitrary hash-valued constants in code or argv.
    if not all(token in src for token in ('zipfile.ZipFile(','.writestr(','SHA256.json',
            'hashlib.sha256(','sys.argv[1::3]','sys.argv[2::3]','sys.argv[3::3]')):return args
    core={'model.mjb','INITIALIZATION.npz','BINDINGS.json'}
    prefix=None;seen=set();slots=[];jobs=0
    for k in range(3,len(args),3):
        path,name,digest=before[k:k+3]
        if (not path.startswith('/inputs/') or not args[k].startswith('/inputs/') or
                args[k+1:k+3]!=[name,digest] or name in seen):return args
        old=path[8:];new=args[k][8:]
        ref=request.get('inputs',{}).get(old)or{}
        if not re.fullmatch('[a-f0-9]{64}',digest)or ref.get('sha256')!=digest:return args
        if name in core:
            if old!=new or not old.endswith('_'+name):return args
            stem=old[:-len(name)-1]
            if not re.fullmatch('candidate_[a-zA-Z0-9_.-]+',stem)or prefix not in (None,stem):return args
            prefix=stem
        else:
            if (old==new or not all(re.fullmatch('job_artifact_[a-f0-9]{32}',h) for h in (old,new)) or
                    ref.get('origin_artifact')!=name or not ref.get('origin_job') or
                    not ref.get('origin_request_sha256') or not ref.get('origin_result_sha256')):return args
            jobs+=1
        seen.add(name);slots.append((k+2,new,name,name not in core))
    if not jobs or not core<=seen:return args
    result=_PackageArgs(args);result.slots=slots
    return result
