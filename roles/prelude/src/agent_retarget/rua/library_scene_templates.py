"""Bridge the two pre-Job, development-qualified Prelude template receipts.

No catalog match grants evidence status. A run binds a current scene and
returns a case-script measurement via the ordinary Workbench.
"""
import json
from .program import ToolFeedbackError

# Legacy receipts predate qualification_sha256 in source_job. Limit the old
# import adapter to those immutable, verified payloads, never to arbitrary code.
# Preserve exact reads of the stock record, excluded from recommendations.
BEARING='workbench:measure-source-bearing-windows-6ef0d77f3b50d406'
STOCK='workbench:measure-installed-stock-motion-ede17421ae6fafab'
_QUALIFIED={
 BEARING:('bearings_source.py','b2a0d5d0166ba8ef54c10375eef41ae512b8fe3893dcd0957160238049799983',
  'd30d4ad2217e6f991e606e47830228c51f29e25f3a092265d93bda6806704dde'),
 STOCK:('stock_motion.py','9ab6ed4c4e5db8820a53df24b58f8408b8d4dd7ce638a41bbad5c50e785eb940',
  'e84e0860c71c59a3a90ee724d97c5dcd110539a365aa1f429ea43b9a6bee3c97')}
_INPUTS=('ASSETS.json','prelude_source_motion.npz')

def active(shared):
    for key,item in (shared or {}).items():
        name,sep,chosen=item.get('method','').partition('/')
        if sep and chosen!=key:continue
        if (key==_QUALIFIED[BEARING][0] and name.startswith(('task-code:','workbench:'))
                and (item.get('prelude_bearing_parameters') or
                    (item.get('sha256')==_QUALIFIED[BEARING][1] and name.startswith('task-code:')))):
            return True
        proof=_QUALIFIED.get(name)
        if proof and (key,item.get('sha256'))==proof[:2]:return True
    return False

def verify(name):
    from . import library_jobs as jobs,workbench_learning as wl
    from .case_workbench import file_hash
    found=jobs.exact(name)
    if found is None:raise ToolFeedbackError('Choose an installed Prelude method in this stage.')
    folder,source=found
    filename,digest,signature=_QUALIFIED[name]
    q=folder/'QUALIFIED.json';p=folder/'PROVENANCE.json'
    if not q.is_file()or file_hash(q)!=signature or file_hash(p)!=json.loads(q.read_bytes())['method']['sha256']:
        raise ToolFeedbackError('This Prelude template has lost its recorded qualification identity.')
    if source.get('source_job',{}).get('stage')!='reference.scene_completion' or source.get('code',{}).get(filename,{}).get('sha256')!=digest:
        raise ToolFeedbackError('The template script or stage differs from the verified one.')
    wl._promotion_files(folder,source)
    return source

def card(method):
    name=method.get('name')
    if name not in _QUALIFIED:return None
    source=verify(name)
    if name!=BEARING:return None
    args=dict(name=name,scene_handle='<current scene_handle>',reason='Measure the selected source support interval',
              request={'role_values':source['invocation']['arguments']},wait_s=30)
    return dict(status='needs_binding',ready=False,ready_to_run=False,kind='measure',tool='run_case_skill',
                arguments_to_complete=args,code_mounts={'code_files':[name]},outputs=source['declared_outputs'],
                usage='objects=[tracked object ID, support ID or exact installed support body]. '
                      'windows_s=[[start_s,end_s],...]. Each passive interval is independent. '
                      'Use a current scene_handle or import bearings from bearings_source on that scene.')

def invoke(bench,name,scene_handle,request,reason,wait_s,input_handles,phase_id=None):
    from .workbench_learning import bind_project_invocation
    source=verify(name)
    if not isinstance(request,dict)or set(request)-{'role_values','extra_argv'}:
        raise ToolFeedbackError('Supply request.role_values from the method card on your current scene.')
    options=request.get('role_values')
    if not isinstance(options,dict):
        raise ToolFeedbackError('Choose the objects and source seconds using request.role_values.')
    extras=request.get('extra_argv',[])
    if extras and not(isinstance(extras,list)and len(extras)==2 and extras[0]=='--sample-s' and isinstance(extras[1],str)):
        raise ToolFeedbackError('Optional sampling interval uses extra_argv=["--sample-s","0.02"].')
    argv=[*bind_project_invocation(source['example_argv'],options),*extras]
    return bench.run(argv=argv,input_handles=list(input_handles or ()),code_files=[name],timeout_s=source['timeout_s'],
        declared_outputs=source['declared_outputs'],scene_handle=scene_handle,reason=reason,phase_id=phase_id,wait_s=wait_s)


def bearing_args(q,allow_edits=True):
    # Identity controls whether a historical interface has known field names.
    # Only the unmodified qualified source can name its diagnostic file.
    name,digest,_=_QUALIFIED[BEARING]
    a=q.get('argv')or[]
    if (len(a)not in (6,8)or a[:3]!=['python','/code/'+name,'--objects'] or a[4]!='--windows-s'
            or len(a)==8 and a[6]!='--sample-s' or set(q.get('code',{}))!={name}):return
    link=q.get('shared_code',{}).get(name,{})
    actual=link.get('sha256')
    if not actual or q['code'][name].get('sha256')!=actual:return
    if actual==digest and link.get('method','').split('/')[0]==BEARING:return a
    if link.get('prelude_bearing_parameters') and (allow_edits or actual==digest):return a


def _bearing(request,artifact):
    """Use the original output convention only on the actual published entry."""
    return artifact=='bearings.json' and bool(bearing_args(request,allow_edits=False))


def sole_script_json(request,sealed):
    """A directly invoked retained program, one declared JSON and the actual scene inputs."""
    if (not request.get('scene_handle') or request.get('installed_prelude_check') or
            not request.get('shared_code') or len(request.get('declared_outputs',()))!=1 or
            not {'model.mjb','INITIALIZATION.npz','BINDINGS.json','task_card.json'}<=request.get('inputs',{}).keys()):
        return
    name=request['declared_outputs'][0]
    if not name.endswith('.json') or not sealed.get(name):return
    from .library_jobs import identities
    if identities(request).get('source_methods'):
        from .library_prelude_roles import connector
        if name!='face_trials.json' or not connector(request['shared_code']):return name


def offer_results(result, request, folder, job, sealed):
    """Display existing evidence. No launch, approval, extra stage or host verdict."""
    from hashlib import sha256
    from types import SimpleNamespace
    from . import prelude_functional_verifier as fv
    from .case_workbench import relative_path,file_hash

    # Keep one read for each ordinary output and one checked source card only
    # when a functional packet is present. The original workbench consumer
    # re-verifies all snapshots, executable inputs and sealed outputs at use.
    checks=[];diagnostics=[];chosen=[];operation=None
    installed=request.get('installed_prelude_check')
    for artifact in dict.fromkeys(request.get('declared_outputs',())):
        if artifact not in sealed or not artifact.endswith(('.json','.txt','.md')):continue
        named=artifact=='measurement.json' or _bearing(request,artifact)
        try:
            path=relative_path(folder/'artifacts',artifact)
            if not path.is_file():continue
            arg=dict(job=job,artifact=artifact)
            if path.stat().st_size>262144:
                if named and file_hash(path)==sealed[artifact]:chosen.append(arg)
                # Preserve the old bound on polling overhead. Large files still
                # have their exact path and digest in sealed_artifacts.
                continue
            raw=path.read_bytes()
            if sha256(raw).hexdigest()!=sealed[artifact]:continue
            packet=json.loads(raw) if artifact.endswith('.json') else None
            if isinstance(packet,dict) and packet.get('schema')==fv.OUTPUT:
                scope=fv.submission_scope(packet,job,artifact)
                if not scope or not request.get('scene_handle'):continue
                if operation is None:
                    source=folder/'inputs'/'task_card.json'
                    card=fv.read(dict(path=str(source),sha256=request['inputs']['task_card.json']['sha256']))
                    operation=SimpleNamespace(card=card['card'],clock=card['source']['times_s'])
                obj=scope['object_id']
                relations,frames=fv.relation_scope(operation,obj,scope['relation_ids'],scope['source_frames'])
                fv.packet_checks(packet,obj,relations,frames)
                checks.append(scope)
                if named:chosen.append(arg)
            elif named:
                # Explicit measurement.json remains the legacy owner-script
                # convention. It does not grant functional evidence status.
                chosen.append(arg)
                if installed and artifact=='measurement.json':
                    try:
                        from .library_prelude_motion import passive_motion
                        if motion:=passive_motion(request,packet):result['motion']=motion
                    except (TypeError,ValueError,KeyError,AttributeError,ArithmeticError,IndexError,ImportError,RecursionError):
                        # A missing optional summary never hides the original evidence.
                        pass
            else:
                diagnostics.append(arg)
                # Preserve the original filename and generic scope of a
                # single diagnostic. Never select among different outputs or
                # reinterpret a malformed relation/verdict packet as a measurement.
                if (isinstance(packet,(dict,list)) and packet and
                        not (isinstance(packet,dict) and {'schema','checks','status','relation_id'}&packet.keys()) and
                        sole_script_json(request,sealed)==artifact):
                    chosen.append(arg)
        except (OSError,ValueError,KeyError,AttributeError,TypeError,RecursionError):
            # An optional shortcut must not turn a completed script into an
            # exception. The exact original output remains in sealed_artifacts.
            continue
    if len(chosen)==1:
        result['measurement']=chosen[0]
        result['measurement_origin']='installed' if installed else 'case_script'
        result['measurement_use']='owner_diagnostic'
    elif chosen:
        diagnostics.extend(chosen)
    if diagnostics:
        result['diagnostic_files']=diagnostics
        if any(item['artifact']=='face_trials.json' for item in diagnostics):
            from .library_prelude_roles import connector
            if connector(request.get('shared_code') or {}):
                result['diagnostic_scope']='Temporary bearing boxes at source reset. Measure delivered retention with prelude:task-scene-physics, objects=[plug,base], snapshot="episode_initial_state", release_s=duration_s.'
    if checks:
        if len(checks)==len({row['object_id'] for row in checks}):
            result['scene_review_arguments']=dict(scene_handle=request['scene_handle'],functional_checks=checks)
        else:
            # The formal consumer requires one witness per object. Multiple
            # alternatives stay separately selectable by the owner.
            result['functional_check_options']=checks

