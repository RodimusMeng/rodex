"""Retain an interrupted native Generation author at its exact source work order.

A Generation prompt and source image define the semantic order; the launcher,
route and budget define one execution. A completed vendor result is recovered
locally, never re-authored. A terminal answer-free gateway error can continue in
a new private workspace using the prior model/assets and the original journal.
This does not recover unrecorded assistant reasoning or execute a partial reply.
"""
from agent_retarget.site_config import ROOT as _rodex_root
import hashlib
import json
import os
import re
from pathlib import Path

from agent_retarget.common import digest
from .prelude_delivery import bind, read


def _infrastructure(message):
    # The vendor venv only imports attach(); keep host-only program/schema
    # dependencies out of that normal native author process.
    from .program import InfrastructureToolError
    return InfrastructureToolError(message)


def _load(path):
    return json.loads(Path(path).read_bytes())


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def semantic_request(inputs):
    return {k: inputs.get(k) for k in ('prompt','image','source_task_card','reference_view',
                                       'label','reasoning_effort','detail_policy')}


def semantic_key(inputs):
    return _key(semantic_request(inputs))


def _same_account(a,b):
    return bool(a and b and all(a.get(k)==b.get(k) for k in
                   ('provider','base_url','model','account_id','response_mode')))


def _sealed_launcher(execution):
    command=execution['command']
    if len(command)!=1:
        raise ValueError('Expected a single frozen Generation launcher')
    launcher=Path(command[0]).resolve(strict=True)
    package=launcher.parent
    manifest=package/'RELEASE_MANIFEST.json'
    signature=digest(manifest)
    if (launcher.name!='usdcraft_pair_provider' or package.name!='runtime_release_'+signature[:20]
            or _load(manifest)['files'][launcher.name]['sha256']!=execution['launcher_sha256']
            or digest(launcher)!=execution['launcher_sha256']):
        raise ValueError('Generation execution launcher is not the pinned release')
    if 'compiled_opening_probe' in execution:
        module='src/agent_retarget/rua/usdcraft_opening_probe.py'
        if (_load(manifest)['files'][module]['sha256']!=execution['compiled_opening_probe']
                or digest(package/module)!=execution['compiled_opening_probe']):
            raise ValueError('Original Generation author capability changed')
    return package


def verify_request(brief, workspace, current):
    """Verify original semantics separately from a permitted launcher change."""
    brief,workspace=Path(brief).resolve(),Path(workspace).resolve()
    prior=workspace/'GENERATION_INPUT.json'
    recorded=_load(prior)
    if (semantic_request(recorded)!=semantic_request(current)
            or recorded.get('semantic_key',semantic_key(recorded))!=semantic_key(current)
            or digest(recorded['image']['path'])!=recorded['image']['sha256']):
        raise _infrastructure('Retained Generation semantic order differs from the current brief')
    if recorded.get('source_task_card'):
        read(recorded['source_task_card'])
    if recorded.get('dispatch_key')==current.get('dispatch_key'):
        # Healthy same-execution recovery needs no historical dependency.
        return recorded
    try:
        effective=current['execution_identity']
        if old:=recorded.get('execution_identity'):
            if _key(old)!=recorded['dispatch_key']:
                raise ValueError('Recorded Generation execution identity changed')
            _sealed_launcher(old)
        else:
            # Legacy GENERATION_INPUT stored only the dispatch hash. Recover
            # its original exact execution from the same raw source plan.
            case=next(p for p in brief.parents if (p/'SOURCE_PLAN.json').is_file())
            source=case/'SOURCE_PLAN.json'
            plan=_load(source)
            origin=_load(case/'run/stages/prelude_raw/RAW_PLAN_ORIGIN.json')
            if (digest(source)!=origin['plan_sha256'] or plan['oakink2_raw']!=origin['source']
                    or not workspace.is_relative_to(case/'run/stages/reference')):
                raise ValueError('Generation legacy source plan does not bind this work order')
            conf=plan['scene_completion']['usdcraft_generation']
            identity=plan['raw_execution_identity'];command=conf['command'];launcher=Path(command[0])
            signature=plan['scene_completion']['input_sha256'][str(launcher)]
            old=dict(effective, command=command, launcher_sha256=signature,
                     checkout=conf['checkout'],model=conf['model'],account_route=identity['target'])
            if 'compiled_opening_probe' in old:
                old['compiled_opening_probe']=digest(launcher.parent/'src/agent_retarget/rua/usdcraft_opening_probe.py')
            package=_sealed_launcher(old)
            if (package.name!=identity['release'] or digest(package/'RELEASE_MANIFEST.json')!=identity['sha256']
                    or _key(old)!=recorded['dispatch_key']):
                raise ValueError('Original legacy dispatch key cannot be reproduced')
        if not _same_account(old.get('account_route'),effective.get('account_route')):
            raise ValueError('Generation continuation cannot change the original provider/account/model')
        if old.get('model')!=effective.get('model'):
            raise ValueError('Original Generation model differs')
    except (OSError,ValueError,TypeError,KeyError,StopIteration) as exc:
        raise _infrastructure('Retained Generation execution identity is not verified: '+str(exc)) from exc
    return recorded


def terminal_author(path, checkout, provider):
    """Distinguish a canonical author result from an explicit failed terminal."""
    path=Path(path).resolve(strict=True)
    text=path.read_text()
    try: result=json.loads(text)
    except json.JSONDecodeError:
        # Legacy stdout may include harmless progress text before its final
        # JSON line. This is not a completed output admission; request/run
        # and terminal journal are independently checked below.
        try: result=json.loads(text.rstrip().rsplit('\n',1)[-1])
        except ValueError as exc:raise _infrastructure('No sealed Generation terminal author record') from exc
    if (not isinstance(result,dict) or result.get('pipeline')!='generation'
            or result.get('provider')!=provider or result.get('status') not in ('failed','generation_ready')):
        raise _infrastructure('Unrecognized Generation author terminal; retain without redispatch')
    rid=result.get('run_id')
    base=Path(checkout).resolve(strict=True)/'data/local/generation_runs'
    if (not isinstance(rid,str) or not re.fullmatch(r'gen_[A-Za-z0-9_.-]{1,91}',rid)
            or Path(result.get('workspace_dir','')).resolve(strict=True)!=base/rid):
        raise _infrastructure('Generation terminal does not bind its exact vendor workspace')
    if result['status']=='generation_ready':
        # Preserve the existing completed-publication parser and its legacy
        # final-line validation; never classify a compiler-ready draft as success.
        from .prelude_usdcraft import generation_response
        result=generation_response(path,checkout,provider)
    return result,base/rid


def _trace(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def _snapshot(path, root, *, omit_cache=False):
    files={}
    if path.exists():
        for entry in sorted(path.rglob('*')):
            if entry.is_symlink():raise ValueError('Author snapshot contains an alias')
            if entry.is_file() and not (omit_cache and '.cadquery_cache' in entry.parts):
                files[entry.relative_to(root).as_posix()]=bind(entry)
    return files


def qualify_interruption(brief, root, previous, current, checkout, provider, *, inherited=None):
    """Read-only transport/semantic/model/observation qualification."""
    brief,root,previous=map(lambda p:Path(p).resolve(strict=True),(brief,root,previous))
    recorded=verify_request(brief,previous,current)
    author=previous/'author.json'
    result,ws=terminal_author(author,checkout,provider)
    if result['status']!='failed':
        raise ValueError('Completed author is handled by local compiler recovery')
    # Only the exact response-free transport failures are automatically resumed.
    # Refusal, invalid_prompt, unknown host failures and incomplete tool
    # execution must stay with the original owner.
    error_text=result.get('error','')
    match=re.fullmatch(r'NvidiaRequestError: NVIDIA Responses request returned HTTP (429|502|503|504)\.',error_text)
    if not match:
        raise ValueError('Generation did not end in a supported answer-free gateway error')
    http=int(match.group(1))
    req=ws/'request.json';vendor=_load(req)
    image=recorded['image'];staged=ws/'inputs/reference.png'
    if (vendor.get('pipeline')!='generation' or vendor.get('run_id')!=result['run_id']
            or vendor.get('prompt')!=recorded['prompt'].strip()
            or vendor.get('input',{}).get('kind')!='text_image'
            or Path(vendor['input']['image_path']).resolve()!=Path(image['path']).resolve()
            or vendor['workspace'].get('input_image_path')!='inputs/reference.png'
            or vendor['workspace'].get('model_path')!='model.py'
            or digest(staged)!=image['sha256']
            or vendor['provider']['model_id']!=current['execution_identity']['model']
            or vendor['provider']['reasoning_effort']!=recorded['reasoning_effort']):
        raise ValueError('Vendor source order, model or staged source image differs')
    log=previous/'author.log'
    text=log.read_text()
    budgets=re.findall(r'Provider Generation \| activity="?starting"? \|[^\n]*max_turns=(\d+)',text)
    runs=re.findall(r"Provider Generation \| activity=\"workspace ready\" \| run_id='([^']+)'",text)
    if len(budgets)!=1 or runs!=[result['run_id']]:
        raise ValueError('Original vendor run or turn allocation is not uniquely recorded')
    limit=int(budgets[0])
    journal=ws/'.provider-run/events.jsonl';events=_trace(journal)
    terminal=events[-1];last=events[-2]
    if (terminal.get('record_type')!='provider.run.failed' or terminal.get('http_status')!=http
            or terminal.get('error_category')!=('http_rate_limited' if http==429 else 'http_server_error')
            or last.get('record_type')!='provider.request.composition'
            or last.get('model_sha256')!=digest(ws/'model.py')
            or any(e.get('record_type')=='provider.run.completed' for e in events)):
        raise ValueError('Generation does not terminate at a verified unexecuted request')
    failed_turn=last['turn'];revision=last['revision']
    if type(failed_turn) is not int or not 1<=failed_turn<=limit or type(revision) is not int or revision<0:
        raise ValueError('Original Generation turn or revision is invalid')
    # Corroborate every earlier response and its actual complete tools.
    # Native journal omits successful read bodies and opaque reasoning; never
    # reconstruct those or claim that the exact private model state survived.
    responses=[e for e in events if e.get('record_type')=='provider.response.completed']
    tools=[e for e in events if e.get('record_type')=='provider.tool.completed']
    if [e['turn'] for e in responses]!=list(range(1,failed_turn)):
        raise ValueError('Unverified Generation response history boundary')
    if any(sum(t.get('turn')==r['turn'] for t in tools)!=r['tool_call_count'] for r in responses):
        raise ValueError('Earlier Generation response has an unknown tool completion')
    if any(t.get('turn',failed_turn)>=failed_turn or
           (t['tool_name']=='finish_generation' and t.get('ok') is True) for t in tools):
        raise ValueError('Generation has a completed decision or unknown tool execution')
    if tools and tools[-1]['revision']!=revision:
        raise ValueError('Latest Generation model revision differs from its tool history')
    wires=sorted((previous/'transport').glob('*.json'))
    if not wires:raise ValueError('Original Generation lacks actual transport receipts')
    wire=_load(wires[-1])
    if (wire.get('outcome')!=f'http_{http}' or wire.get('events')!=0 or wire.get('wire_bytes')!=0
            or wire.get('usage') is not None):
        raise ValueError('No proven answer-free terminal Generation wire attempt')
    if not wire.get('request_sha256') and wire.get('phase')!='input_token_count':
        raise ValueError('Failed Generation wire has no request identity')
    consumed_before=inherited.get('consumed_total',0) if inherited else 0
    original_limit=inherited.get('original_turn_limit') if inherited else limit
    if original_limit-consumed_before!=limit or limit-failed_turn<=0:
        raise ValueError('Original Generation logical allocation is exhausted or changed')
    observation=ws/'image_observation'
    obsfiles=_snapshot(observation,ws)
    manifest=_load(observation/'manifest.json')
    inventory=observation/'observation_inventory.json'
    if (manifest.get('status')!='ready' or manifest.get('schema')!='generation_image_observation'
            or manifest.get('scope')!='generation_image_observation' or not manifest.get('agent_run')
            or manifest.get('primary_image_sha256')!=image['sha256']
            or manifest.get('inventory_sha256')!=digest(inventory)
            or manifest.get('runtime',{}).get('model')!=vendor['provider']['model_id']
            or manifest.get('runtime',{}).get('reasoning_effort')!=recorded['reasoning_effort']):
        raise ValueError('Retained Generation image observation is not verified')
    assets=_snapshot(ws/'assets',ws,omit_cache=True)
    # A new private workspace gets only published source inputs, a verified
    # draft, and readonly original history; current validation is native.
    evidence=dict(kind='native_generation_continuation_v1', root_order=bind(root/'GENERATION_INPUT.json'),
        brief=bind(brief),semantic_key=semantic_key(recorded),previous_order=bind(previous/'GENERATION_INPUT.json'),
        previous_author=bind(author),previous_log=bind(log),previous_run=result['run_id'],
        vendor_request=bind(req),event_journal=bind(journal),last_wire=bind(wires[-1]),
        model=bind(ws/'model.py'),task=bind(ws/'TASK.md'),staged_image=bind(staged),
        assets=assets,observation=obsfiles,revision=revision,completed_turns=len(responses),
        prior_tool_calls=len(tools),failed_turn=failed_turn,original_turn_limit=original_limit,
        consumed_total=consumed_before+failed_turn,remaining_turns=limit-failed_turn,
        prior_continuation=inherited.get('receipt') if inherited else None,
        prior_compiler=bind(ws/'build/compile_report.json') if (ws/'build/compile_report.json').is_file() else None,
        tool_schema_sha256=last['tools_sha256'],known_transport_http=http,unknown_tool_execution=False,completed_tools_replayed=False)
    evidence['successor_run']='gen_resume_'+_key(evidence)[:24]
    return evidence


def _copy_bound(ref,destination):
    import shutil
    source=Path(ref['path']).resolve(strict=True)
    if digest(source)!=ref['sha256']:raise ValueError('Retained Generation file changed')
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as out,source.open('rb') as stream:
        shutil.copyfileobj(stream,out)
    if digest(destination)!=ref['sha256']:raise ValueError('Retained Generation copy changed')


def attach(module, packet, *, prompt, image, label, model, reasoning):
    """Wire the existing vendor Generation author and native finish unchanged."""
    from usdcraft.pipeline.observation import ImageObservationArtifacts
    from usdcraft.generation.observation import build_generation_image_observation_task

    if packet.get('kind')!='native_generation_continuation_v1':
        raise ValueError('Unexpected Generation continuation packet')
    order=read(packet['previous_order'])
    if (semantic_key(order)!=packet['semantic_key'] or semantic_key(read(packet['root_order']))!=packet['semantic_key']
            or order['prompt']!=prompt or order['label']!=label or digest(image)!=order['image']['sha256']
            or read(packet['vendor_request'])['provider']['model_id']!=model
            or order['reasoning_effort']!=reasoning):
        raise ValueError('Generation continuation cannot alter its original scientific work order')
    previous_run=packet['previous_run']
    vendor_root=(_rodex_root / 'third_party/USDCraft/data/local/generation_runs')/previous_run
    if Path(packet['vendor_request']['path']).resolve()!=vendor_root/'request.json':
        raise ValueError('Generation continuation belongs to a different vendor run')
    exact_vendor_paths={'event_journal':'.provider-run/events.jsonl','model':'model.py','task':'TASK.md','staged_image':'inputs/reference.png'}
    for key,rel in exact_vendor_paths.items():
        if Path(packet[key]['path']).resolve()!=vendor_root/rel:
            raise ValueError('Generation continuation dependency leaves the original run')
    for collection in ('assets','observation'):
        for rel,ref in packet[collection].items():
            relative=Path(rel)
            base='assets' if collection=='assets' else 'image_observation'
            if (relative.is_absolute() or relative.parts[:1]!=(base,) or '..' in relative.parts
                    or Path(ref['path']).resolve()!=vendor_root/relative):
                raise ValueError('Generation continuation asset leaves the original run')
    for key in ('brief','previous_author','previous_log','event_journal','last_wire','model','task','staged_image'):
        ref=packet[key]
        if digest(ref['path'])!=ref['sha256']:raise ValueError('Retained Generation continuation dependency changed: '+key)
    if not 0 < packet['remaining_turns'] == packet['original_turn_limit']-packet['consumed_total']:
        raise ValueError('Generation continuation budget is inconsistent')
    # Restore exact original external observation; no new image-observation
    # author or silent fallback. Vendor promotes only after its ordinary
    # native author finish and clean compiler gate.
    def observe(**kwargs):
        path=Path(kwargs['image_path'])
        if digest(path)!=packet['staged_image']['sha256']:
            raise ValueError('Generation continuation image changed')
        output=Path(kwargs['output_dir'])
        for rel,ref in packet['observation'].items():
            parts=Path(rel).parts
            if len(parts)<2 or parts[0]!='image_observation' or '..' in parts:
                raise ValueError('Invalid retained Generation observation path')
            _copy_bound(ref,output/Path(*parts[1:]))
        manifest=_load(output/'manifest.json')
        inventory=output/'observation_inventory.json'
        original_task=output/'agent/TASK.md'
        if (digest(inventory)!=manifest['inventory_sha256']
                or manifest['primary_image_sha256']!=digest(path)
                or manifest['runtime']['model']!=model or manifest['runtime']['reasoning_effort']!=reasoning
                or original_task.read_text().strip()!=build_generation_image_observation_task().strip()):
            raise ValueError('Retained Generation observation contract changed')
        return ImageObservationArtifacts(output,inventory,output/'manifest.json',_load(inventory),manifest['attempts'])
    # Confirm exact original native tool contract, including the existing
    # opening-probe tool if this work order used it.
    from usdcraft.pipeline.provider.telemetry import request_composition
    tools=module.build_generation_tool_schemas()
    if request_composition([],tools,previous_item_count=0)['tools_sha256']!=packet['tool_schema_sha256']:
        raise ValueError('Generation continuation tool contract changed')
    module.run_generation_image_observation_via_provider=observe

    base=module.GenerationToolExecutor
    class RetainedExecutor(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Never mutate the prior vendor model or assets.
            model_path=self.workspace.model_path
            model_path.write_bytes(Path(packet['model']['path']).read_bytes())
            if digest(model_path)!=packet['model']['sha256']:raise ValueError('Generation model restoration differs')
            for rel,ref in packet['assets'].items():
                path=Path(rel)
                if path.is_absolute() or path.parts[:1]!=('assets',) or '..' in path.parts:
                    raise ValueError('Invalid retained Generation asset path')
                _copy_bound(ref,self.workspace.root/path)
            self.revision=packet['revision']
            refs={'original_task.md':packet['task'],'events.jsonl':packet['event_journal']}
            if packet['prior_compiler']:refs['prior_compile_report.json']=packet['prior_compiler']
            ancestor=packet.get('prior_continuation')
            i=0
            while ancestor:
                inherited=read(ancestor);i+=1
                if (i>packet['original_turn_limit'] or inherited['root_order']!=packet['root_order']
                        or inherited['semantic_key']!=packet['semantic_key']):
                    raise ValueError('Generation continuation ancestry is invalid')
                refs[f'earlier_{i:03d}_events.jsonl']=inherited['event_journal']
                refs[f'earlier_{i:03d}_task.md']=inherited['task']
                ancestor=inherited.get('prior_continuation')
            for name,ref in refs.items():
                dest=self.workspace.root/'resume_evidence'/name
                _copy_bound(ref,dest)
                self.extra_readable_files['resume/'+name]=dest
            # A prior check result is evidence, not a fresh build receipt.
            # The ordinary native tools decide whether current code passes.
    module.GenerationToolExecutor=RetainedExecutor

    # Use the vendor's existing budget accounting and finish authority. The
    # canonical old prompt is preserved separately; the suffix only explains
    # how to access the retained actual state. No response fragment is reused.
    module.DEFAULT_PROVIDER_MAX_TURNS=packet['remaining_turns']
    harness=module.ProviderHarness
    class RetainedHarness(harness):
        def run(self,*,prompt,**kwargs):
            events=_trace(Path(packet['event_journal']['path']))
            last_tools=[dict(turn=t['turn'],tool=t['tool_name'],ok=t['ok'],revision=t['revision'])
                for t in events if t.get('record_type')=='provider.tool.completed'][-12:]
            prompt += ('\n\nResume this same interrupted Generation work order, not a new object. '
                f'The original author completed {packet["completed_turns"]} answered turns in its last attempt; '
                f'cumulative consumed turns {packet["consumed_total"]}/{packet["original_turn_limit"]}. '
                'Only the remaining budget is available. model.py and assets are the exact retained draft. '
                'Prior tools are not replayed. Read the current model and the prior actual event journal at '
                'resume/events.jsonl, or original task at resume/original_task.md if needed. Earlier attempts, if present, are in resume/earlier_* files. '
                'The last gateway request produced no answer or tool effect. Continue from the draft, '
                'verify the current compiled result through native tools and choose your own finish_generation. '
                'Prior validation does not certify the newly staged build. '
                'Last recorded completed tools: '+json.dumps(last_tools))
            return super().run(prompt=prompt,**kwargs)
    module.ProviderHarness=RetainedHarness
