"""An optional in-program view of a named current measurement, never another case's arrays."""
from hashlib import sha256
from pathlib import Path
import json
import re

_TABLE = {}
_OID = re.compile(r'O[0-9]+@[0-9]+@[0-9]+|[OCS][0-9]{5}')
_PROMPTS={'gt':('target',),'full':('tube','beaker','rack'),'guide':('G','B'),
          'targets':('original role 0','original role 1','original role 2')}


def _require(ok, message):
    if not ok:
        from .program import ToolFeedbackError
        raise ToolFeedbackError(message)


def contract(spec,slots):
    """Exact approved producer, original consumer and sealed script, independent of display names."""
    row=_TABLE.get(spec['id'])
    if not row:return
    receipt=spec['receipt']
    if (receipt['job'],receipt['request_sha256'],receipt['result_sha256'])!=(row['consumer'],row['request'],row['result']):return
    meta=slots.get(row['slot'],{})
    if any(meta.get(k)!=v for k,v in row['input'].items()):return
    if len(spec['files'])==1 and sha256(spec['files'].get(row['script'],b'')).hexdigest()==row['script_sha256']:
        return row


def describe(spec,slots,needed,card):
    row=contract(spec,slots)
    if not row or row['slot'] not in needed:return
    layout=row['layout']
    short=({'replay':'current|selected_parent'} if layout=='seated' else {'draft_id':'<chosen observation draft ID>'})
    example={'inputs':{str(needed.index(row['slot'])):short}}
    if row['role_order']:
        example['objects']={o:'<matching '+row['role_names'][o]+' ID>'for o in row['role_order']}
    if len(needed)>1 and all(h.startswith('history_') or h==row['slot'] for h in needed):
        card['input_example']='Use the displayed numbered Job slot, or request.inputs='+str(short).replace("'",'"')
    card['binding']['instead_of_'+layout+'_job']=example
    card['binding']['projection']=('Selected independent replay and this probe. Keep probe object, reference and timing explicit.'
        if layout=='seated' else 'Choose an observation and a separate control_reference. Include mapped object IDs. Source times and geometry assumptions remain editable.')


def choose(spec,slots,overrides,req,chosen,argv):
    alternatives={h:value for h,value in overrides.items()
        if h.startswith('job_artifact_') and isinstance(value,dict)
        and ('draft_id' in value or 'replay' in value)}
    if not alternatives:return
    row=contract(spec,slots)
    _require(row and set(alternatives)=={row['slot']},'No verified projection for that input. Supply a current Job receipt instead.')
    slot=row['slot'];value=overrides.pop(slot);layout=row['layout']
    _require(argv is None,'Choose a projection with the method’s original argv, or supply your own program.')
    if layout=='seated':
        role=value.get('replay')
        _require(set(value)=={'replay'} and role in ('current','selected_parent'),'Select current or selected_parent independent replay.')
        prefix='parent_actual_' if role=='selected_parent' else 'actual_'
        return dict(row=row,archive=prefix+'execution.npz',handles=[prefix+'EXECUTION.json','case_replay_selection.json'],objects=(),replay=role)
    did=value.get('draft_id')
    _require(set(value)=={'draft_id'} and isinstance(did,str) and re.fullmatch('[a-f0-9]{64}',did),
             'Pass the full measured draft_id in this input slot. Select its output control separately.')
    _require(chosen,'Supply an explicit control_reference for the target program, independently of the measured draft.')
    mapped=req.get('objects',{})
    _require(isinstance(mapped,dict) and all(isinstance(mapped.get(o),str) and _OID.fullmatch(mapped[o]) for o in row['role_order']),
             'Set request.objects for the displayed exported object roles. The method cannot infer them from a new case.')
    objects=tuple(mapped[o]for o in row['role_order'])
    from .library_jobs import OBJECT
    source_roles=set(row['role_order'])|set(OBJECT.findall(spec['files'][row['script']].decode()+'\n'+'\n'.join(spec['argv'])))
    targets=[mapped.get(o,o) for o in source_roles]
    _require(all(isinstance(o,str) and _OID.fullmatch(o)for o in targets) and len(set(targets))==len(targets),
             'Each separate source role requires a distinct mapped object.')
    prefix='draft_'+did+'_'
    return dict(row=row,archive=prefix+'execution.npz',handles=[prefix+'reference.npz','original_native_reference.npz',
        'compiled_model.mjb','compiled_BINDINGS.json','compiled_reference.npz'],objects=objects)


def install(plan,files,args):
    """Keep one program, replacing exactly one data read. Never mutate the archived script."""
    row=plan['row'];name=row['script'];idx=row['position']
    old='np.load(sys.argv[%d])'%idx
    original=files[name].decode()
    _require(original.count(old)==1 and args.count('/inputs/'+plan['archive'])==1,
             'The selected source no longer has one matching input read. Use a Job for the edited method.')
    extra=(',replay='+repr(plan['replay'])+',probe=sys.argv[1]' if plan.get('replay') else ',objects='+repr(plan['objects']))
    new='_current_projection(sys.argv[%d],%r%s)'%(idx,row['layout'],extra)
    code='from agent_retarget.rua.library_projection import project as _current_projection\n'+original.replace(old,new)
    files[name]=code.encode()


class _Arrays(dict):
    @property
    def files(self):
        return list(self)


def _replay(path,root,role,probe):
    from agent_retarget.common import digest
    from .probe_trace import load_arrays
    selection=json.loads((root/'case_replay_selection.json').read_bytes())
    roles=selection['actual_replay_roles']
    row=roles.get(role)
    if role=='selected_parent' and not row and selection['selected_parent_version']==selection['current_reference_version']:
        row=roles.get('current')
    label='current_reference_version'if role=='current'else 'selected_parent_version'
    if (not row or not row.get('trial_id') or not row.get('reference_version') or row.get('reference_version')!=selection.get(label)
            or (row is roles.get('current') and row['trial_id']!=selection.get('current_preflight'))):
        raise ValueError('The selected replay is unavailable.')
    prefix='actual_'if role=='current' else 'parent_actual_'
    if path.name!=prefix+'execution.npz' or not re.fullmatch(r'probe_[0-9a-f]{20}_[0-9a-f]{64}_result\.json',probe.name):
        raise ValueError('Select the replay and its comparison probe explicitly.')
    report=json.loads((root/(prefix+'EXECUTION.json')).read_bytes())
    trace=json.loads(probe.read_bytes())
    archive=report['input_sha256']
    if not (report.get('independently_replayed') is True and report.get('full_source_coverage') is True
            and not report.get('failure') and digest(path)==archive['execution.npz']==row.get('execution_sha256')
            and archive['model.mjb']==row.get('model_sha256')==trace['visual_state']['model_sha256']):
        raise ValueError('Comparison needs an independently replayed archive on the probe model.')
    arrays=load_arrays(path,'reference_source_time_s','qpos')
    t=arrays['reference_source_time_s']
    rows=trace['observations']
    if (not rows or not len(t) or len(t)!=len(arrays['qpos'])
            or t[0]>rows[0]['time_s']+1e-9 or t[-1]<rows[-1]['time_s']-1e-9):
        raise ValueError('The replay does not cover this probe.')
    return _Arrays(t=t,q=arrays['qpos'])


def project(archive,layout,*,objects=(),inputs='/inputs',replay=None,probe=None):
    """Evaluate the original numeric projection inside the selected program. No file writes or control changes."""
    path=Path(archive);root=Path(inputs)
    if path.parent!=root:raise ValueError('Use an exact mounted archive.')
    if layout=='seated':
        if replay not in ('current','selected_parent') or not probe or Path(probe).parent!=root:
            raise ValueError('Choose the independent replay and probe used for this comparison.')
        return _replay(path,root,replay,Path(probe))
    if not re.fullmatch(r'draft_[0-9a-f]{64}_execution\.npz',path.name) or replay or probe:
        raise ValueError('Use a named full diagnostic draft.')
    from agent_retarget.common import digest
    companion=lambda name:path.with_name(path.name.removesuffix('execution.npz')+name)
    metadata=json.loads(companion('EXECUTION.json').read_bytes())
    clock=companion('reference.npz')
    if clock.exists() and digest(clock)!=json.loads(companion('protocol.json').read_bytes())['reference_sha256']:
        raise ValueError('The observation clock does not match the selected diagnostic.')
    if metadata.get('full_source_coverage') is not True or metadata.get('failure'):
        raise ValueError('This export needs complete source coverage. A partial diagnostic is still available via recorded_draft.')
    import numpy as np
    from .probe_trace import recorded_draft
    source=recorded_draft(path,inputs=root)
    g=source['gt']['objects']
    t,q,u=source['time_s'],source['qpos'],source['ctrl']
    if (len(t)!=metadata.get('control_frames') or len(t)!=len(q) or len(t)!=len(u)
            or not np.all(np.diff(t)>0) or len(objects)!=len(_PROMPTS.get(layout,()))
            or len(set(objects))!=len(objects) or not set(objects)<=g.keys()):
        raise ValueError('Check selected object roles and the complete measured clock.')
    target=lambda key:g[key]['target_body_xyz_wxyz']
    if layout=='basis':return _Arrays(t=t,q=q,u=u,**{o:target(o)for o in g})
    if layout=='gt':return _Arrays(time_s=t,ctrl=u,target=target(objects[0]))
    if layout=='full':return _Arrays(t=t,q=q,u=u,**{key:target(o) for key,o in zip(_PROMPTS['full'],objects)})
    if layout=='guide':return _Arrays(time_s=t,qpos=q,ctrl=u,G=target(objects[0]),B=target(objects[1]))
    if layout=='targets':
        # Preserve the explicit role order even when the current IDs sort differently.
        return _Arrays(time=t,targets=np.stack([target(o)for o in objects],axis=1),ids=np.array(objects))
    if layout=='down':
        return _Arrays(t=t,u=u,**{o+'_'+k:e[k] for o,e in g.items() for k in ('target_body_xyz_wxyz','actual_body_xyz_wxyz')})
    raise ValueError('Unknown projection.')


# Site-owned seed data is provided only in the hash-bound deployment build.
