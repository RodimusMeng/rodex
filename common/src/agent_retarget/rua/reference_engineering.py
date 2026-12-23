"""Recovery of failed host primitives without redrawing completed observations.

The old model sessions and provider reservations remain immutable evidence.
A new bounded reference workbench imports only validated numerical artifacts.
"""
from pathlib import Path
import json
import time
from agent_retarget.common import dump, digest


def validate_cache(path, plan_path):
    path,plan_path=Path(path).resolve(),Path(plan_path).resolve()
    c=json.loads(path.read_text())
    if c.get('schema')!='dex-estimated-provider-cache-v1' or c.get('original_plan')!=str(plan_path) or c.get('original_plan_sha256')!=digest(plan_path):
        raise ValueError('Engineering cache requires the unchanged original reference plan')
    for p,h in c['engineering_input_sha256'].items():
        if digest(p)!=h:raise ValueError('Engineering recovery evidence changed')
    wait=json.loads(Path(c['original_wait']).read_text())
    if wait.get('source')!='subprocess.Popen.wait' or type(wait.get('returncode')) is not int:
        raise ValueError('Original host process must have a real terminal wait')
    if c['source_manifest_sha256']!=digest(json.loads(plan_path.read_text())['manifest']):
        raise ValueError('Engineering cache changed its source')
    return c


def retain_terminal_workbench(plan_path,stage,wait,output):
    """Bind already completed providers and a terminal static reference role.

    All reservations remain in the restored provider namespace. Therefore the
    import-only counter base is zero; the exact existing STATE/folders retain
    every original consumed call. No provider or model is executed here.
    """
    plan_path,stage,wait,output=map(lambda p:Path(p).resolve(),(plan_path,stage,wait,output))
    plan=json.loads(plan_path.read_text());terminal=json.loads(wait.read_text())
    if terminal.get('source')!='subprocess.Popen.wait' or type(terminal.get('returncode')) is not int:
        raise ValueError('Retained workbench needs its real process exit')
    if json.loads((stage/'PROVIDER_PLAN.json').read_text())!=plan:
        raise ValueError('Retained provider plan changed')
    if any(stage.rglob('execution/EXECUTION.json')):
        raise ValueError('Static reference restoration cannot repeat physical execution')
    for p,sha in plan['input_sha256'].items():
        if digest(p)!=sha:raise ValueError('Original source input changed')
    output.mkdir(parents=True,exist_ok=False)
    provider=stage/'perception';state=json.loads((provider/'STATE.json').read_text())
    counts={k:len(list(provider.glob(k+'_???'))) for k in plan['perception']['providers']}
    for k,n in counts.items():
        if n>plan['perception']['max_calls'][k]:raise ValueError('Original provider reservations exceed frozen budget')
    sessions={str(p):digest(p) for p in stage.rglob('SESSION.json')}
    files=[plan_path,wait,provider/'POLICY.json',provider/'STATE.json',stage/'session/SESSION.json']
    files += list((stage/'session').glob('round_*/model/requests/*.json'))
    files += list((stage/'session').glob('round_*/program/RESULT.json'))
    restoration=dict(original_stage=str(stage),original_wait=str(wait),completed_tools_replayed=False,
        original_answers_redrawn=False,provider_inference_repeated=False,physics_steps=0,
        preserved_provider_reservations=counts)
    dump(output/'RESTORATION.json',restoration);files.append(output/'RESTORATION.json')
    cache=dict(schema='dex-estimated-provider-cache-v1',source_manifest_sha256=digest(plan['manifest']),
        original_plan=str(plan_path),original_plan_sha256=digest(plan_path),original_wait=str(wait),
        engineering_reason='Restore the same existing provider namespace and static reference after a nested hand-stage interruption. Read current state; no full preparation/perception restart.',
        original_sessions=sessions,prior_provider_counts={},restored_namespace_reservations=counts,
        prior_provider_cost=[],public_program_history=[],geometry=state.get('geometry'),gravity=state.get('gravity'),
        masks={},hands={},objects={},engineering_input_sha256={**sessions,**{str(p):digest(p) for p in files}})
    path=output/'CACHE.json';dump(path,cache);validate_cache(path,plan_path);return path


def restore_failed_depth(plan_path, original_stage, original_wait, fault, output):
    """Execute the first recorded, unreserved depth request after host repair.

    This is a service restoration, not a new model decision. A partial/completed
    provider reservation is never redrawn through this entry point.
    """
    from .perception import PerceptionTools
    plan_path,stage,wait,fault,output=map(lambda p:Path(p).resolve(),(plan_path,original_stage,original_wait,fault,output))
    plan=json.loads(plan_path.read_text());terminal=json.loads(wait.read_text())
    if terminal.get('source')!='subprocess.Popen.wait':raise ValueError('Real process exit required')
    if not fault.is_file() or (stage.parent.parent/'retarget').exists():raise ValueError('Host fault evidence and no downstream work required')
    for p,h in plan['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Original frozen input changed')
    original=stage/'perception';state=json.loads((original/'STATE.json').read_text())
    if state.get('geometry') or list(original.glob('moge_???')):
        raise ValueError('Never redraw a reserved or completed numerical request')
    trace_path=None;call=None
    for p in sorted((stage/'session').glob('round_*/program/TOOL_TRACE.json')):
        for entry in json.loads(p.read_text()):
            if entry['name']=='estimate_depth' and not entry['feedback']['ok']:
                trace_path,call=p,entry;break
        if call is not None:break
    if call is None:raise ValueError('No original failed depth primitive')
    output.mkdir(parents=True,exist_ok=False)
    receipt=dict(schema='dex-reference-host-primitive-restoration-v1',original_plan=str(plan_path),
        original_plan_sha256=digest(plan_path),original_stage=str(stage),original_wait=str(wait),
        original_trace=str(trace_path),original_call=call,model_decision_repeated=False,
        completed_inference_repeated=False,GT_loaded=False,started_unix_s=time.time(),state='running')
    dump(output/'RESTORATION.json',receipt)
    tools=PerceptionTools(plan,original,lambda:None,resume=True)
    feedback=tools.estimate_depth(*call['args'],**call['kwargs'])
    receipt.update(state='complete',feedback=feedback,completed_unix_s=time.time())
    dump(output/'RESTORATION.json',receipt)
    state=json.loads((original/'STATE.json').read_text())
    history=[];sessions={};cost=[]
    for session in sorted(stage.rglob('SESSION.json')):
        sessions[str(session)]=digest(session)
    for p in sorted((stage/'session').glob('round_*/program/RESULT.json')):
        code=p.parent/'program.py'
        history.append(dict(program=code.read_text() if code.exists() else None,result=json.loads(p.read_text())))
    for p in sorted(original.glob('*/EXECUTION.json')):
        cost.append(dict(path=str(p),sha256=digest(p),value=json.loads(p.read_text())))
    counts={k:len(list(original.glob(k+'_???'))) for k in plan['perception']['providers']}
    evidence={str(p):digest(p) for p in (plan_path,wait,fault,trace_path,original/'POLICY.json',original/'STATE.json',output/'RESTORATION.json')}
    evidence.update(sessions)
    for p in (stage/'session').glob('round_*/model/requests/*.json'):evidence[str(p)]=digest(p)
    for p in (stage/'session').glob('round_*/program/RESULT.json'):evidence[str(p)]=digest(p)
    cache=dict(schema='dex-estimated-provider-cache-v1',source_manifest_sha256=digest(plan['manifest']),
        original_plan=str(plan_path),original_plan_sha256=digest(plan_path),original_wait=str(wait),
        engineering_reason='Host GPU admission rejected configured lazy leasing before reservation. Same original failed depth primitive has now completed. All original observations, programs, failures and costs remain. Continue from current evidence; do not redraw depth or masks.',
        original_sessions=sessions,prior_provider_cost=cost,prior_provider_counts=counts,
        public_program_history=history,geometry=state['geometry'],gravity=state.get('gravity'),
        masks={},hands={},objects={},engineering_input_sha256=evidence)
    path=output/'CACHE.json';dump(path,cache);validate_cache(path,plan_path)
    return path


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for key in ('plan','stage','wait','fault','output'):p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args();print(restore_failed_depth(a.plan,a.stage,a.wait,a.fault,a.output))


def restore_experience(path,origin,output,*,development=False):
    """Reuse the exact old library; engineering continuation cannot introduce one."""
    from .experience import retrieve,load
    prior=json.loads((Path(origin)/'EXPERIENCE_INPUT.json').read_text())
    library=load(path,allow_candidate=development)
    entries=[e for e in library['entries'] if e['role']=='reference']
    expected=dict(bundle_sha256=digest(path),content_sha256=library['content_sha256'],
        role='reference',entries=entries,development_candidate=library['status']=='candidate')
    if prior!=expected:
        raise ValueError('Engineering continuation cannot change the original frozen library')
    return retrieve(path,'reference',output,development=development)


def restore_reference_state(plan,output,receipt):
    """Restore completed pre-publication work under the original remaining cap."""
    import shutil
    from .reference_revision import _history
    receipt=Path(receipt).resolve();r=json.loads(receipt.read_text())
    for p,h in r['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Reference restoration evidence changed')
    origin=Path(r['origin']);output=Path(output)
    old=json.loads((origin/'PROVIDER_PLAN.json').read_text())
    if {k:v for k,v in plan.items() if k!='perception_cache' and k!='input_sha256'}!={k:v for k,v in old.items() if k!='perception_cache' and k!='input_sha256'}:
        raise ValueError('Reference restoration changed original stage fields')
    if any(plan['input_sha256'].get(p)!=h for p,h in old['input_sha256'].items()):raise ValueError('Original source inputs changed')
    history,scenes,estimates=_history(origin,terminal_wait=r['wait'])
    remaining=old.get('max_rounds',4)-len(history)
    if remaining<1:raise ValueError('Original stage logical budget exhausted; cannot silently reset it')
    prepared=None
    if any((origin/'candidates').glob('*')):
        from .reference_revision import prepared_transport_state
        static=r.get('static_preparations',{})
        for parent in static.values():
            for name in ('protocol.json','model.mjb','INITIALIZATION.npz'):
                p=str(Path(parent)/name)
                if r['input_sha256'].get(p)!=digest(p):
                    raise ValueError('Completed static preparation lacks restoration binding')
        prepared=prepared_transport_state(origin,old,terminal_wait=r['wait'],static_preparations=static)
    for p in (origin/'perception').glob('*/EXECUTION.json'):
        if json.loads(p.read_text()).get('state')=='running':raise ValueError('A provider is still running; never repeat it')
    shutil.copytree(origin/'observations',output/'observations')
    if (origin/'calibrated_video').is_dir():
        shutil.copytree(origin/'calibrated_video',output/'calibrated_video')
    if (origin/'perception').is_dir():
        target=output/'perception';target.mkdir()
        for p in (origin/'perception').iterdir():
            if p.is_dir(): (target/p.name).symlink_to(p.resolve(),target_is_directory=True)
            elif p.is_file():shutil.copy2(p,target/p.name)
    elif old.get('perception'):
        raise ValueError('Original declared perception namespace is missing')
    if (origin/'reference_programs').is_dir():
        shutil.copytree(origin/'reference_programs',output/'reference_programs')
    result=dict(parent=str(origin),parent_wait=r['wait'],parent_session_sha256=digest(origin/'session/SESSION.json'),
        prior_rounds=history,remaining_logical_rounds=remaining,scene_candidates=scenes,
        estimate_inspections=estimates,scene_calls_consumed=sum(c['name'] in ('fit_scene_surfaces','fit_scene_cuboid','complete_scene_support') for h in history for c in h['execution'].get('tool_calls',[])),
        exact_physical_resume=False,completed_programs_replayed=False,
        reason=r['reason'],restoration_receipt=str(receipt),restoration_receipt_sha256=digest(receipt))
    if prepared is not None:
        result['candidate_count']=prepared['candidate_count'];result['prepared_bindings']={}
        for handle,item in prepared['prepared'].items():
            replacement=r.get('prepared_revisions',{}).get(handle)
            folder=output/'candidates'/handle;folder.mkdir(parents=True)
            shutil.copy2(item['folder']/'REQUEST.json',folder/'REQUEST.json')
            source=Path(replacement['source_bundle']) if replacement else item['adapter'].bundle
            parent=Path(replacement['prepared']) if replacement else item['parent']
            (folder/'inputs').symlink_to(source.resolve(),target_is_directory=True)
            (folder/'prepared').symlink_to(parent.resolve(),target_is_directory=True)
            result['prepared_bindings'][handle]=dict(folder=str(folder),source_bundle=str(folder/'inputs'),
                parent=str(folder/'prepared'),scene_handle=item['scene_handle'],
                construction_carry=replacement.get('construction_carry') if replacement else None,
                estimate_evidence=replacement.get('estimate_evidence', replacement.get('upstream_repair')) if replacement else None,
                hand_work=replacement.get('hand_work',str(item['folder']/'hand_refinement')) if replacement else str(item['folder']/'hand_refinement'),
                upstream_revision=max([0]+[int(p.name.rsplit('_',1)[-1]) for p in (origin/'reference_revisions').glob(handle+'_*')]))
    dump(output/'CONTINUATION.json',result)
    return result
