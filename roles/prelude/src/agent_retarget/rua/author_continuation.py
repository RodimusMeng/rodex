"""Restart an interrupted Reconstruction author from its last validated generated revision."""
from agent_retarget.site_config import ROOT as _rodex_root
from copy import deepcopy
import json
from pathlib import Path

from agent_retarget.common import digest
from .prelude_delivery import bind, read

ROOT=(_rodex_root / 'third_party/USDCraft/data/local')


def resume_validated_author(failed_author,*,feedback=None):
    """Return a signed input for reconstruct_object. The original vendor finish still runs."""
    from .scene_reconstruction_artifacts import reconstruction_terminal
    terminal_path=Path(failed_author['path'])
    if bind(terminal_path)!=failed_author:
        raise ValueError('Changed interrupted author receipt')
    failed,_=reconstruction_terminal(terminal_path.read_text())
    prior=Path(failed_author['path']).parent
    request=json.loads((prior/'INPUT.json').read_bytes())
    old=read(bind(prior/'FUNCTIONAL_PAIR.json'))
    if old!=request.get('functional_context') or failed.get('provider')!=(request.get('account_route') or {'provider':'gateway'})['provider'] or failed.get('pipeline')!='reconstruction' or failed.get('status')!='failed':
        raise ValueError('Expected the interrupted Gateway reconstruction of this pair')
    rid=failed['run_id']
    if Path(rid).name!=rid or not rid.startswith('recon_'):
        raise ValueError('Invalid vendor run ID')
    ws=(ROOT/'reconstruction_author_runs'/rid).resolve(strict=True)
    if Path(failed['workspace_dir']).resolve(strict=True)!=ws or ws.parent!=ROOT/'reconstruction_author_runs':
        raise ValueError('Cannot bind this vendor workspace')
    run=ROOT/'reconstruction_runs'/rid
    source_info=read(bind(run/'approved_inputs/manifest.json'))
    vend=read(bind(run/'request.json'))
    entries=[row for row in source_info['source']['files'] if row.get('entry') is True]
    if (len(entries)!=1 or vend['label']!=old['target'] or source_info['semantic_image']['sha256']!=request['source_image_sha256']
            or entries[0]['sha256']!=request['geometry_input_sha256']):
        raise ValueError('Vendor immutable inputs differ from the sealed author request')
    trail=ws/'.provider-run/events.jsonl'
    events=[json.loads(l) for l in trail.open()]
    if events[-1].get('record_type')!='provider.run.failed' or events[-1].get('error_category') not in {'transport_http_protocol','transport_error','transport_timeout','http_server_error','http_rate_limited'}:
        raise ValueError('Last author did not stop at a transport interruption')
    latest=next(e for e in reversed(events) if e['record_type']=='provider.request.composition')
    validated=next((e for e in reversed(events) if e.get('tool_name')=='validate_model' and e.get('ok') and e.get('output',{}).get('diagnostics_complete')),None)
    sig=digest(ws/'model.py')
    if sig!=latest['model_sha256']:
        raise ValueError('The stopped author source differs from its last composed request')
    current_validated=bool(validated and validated['revision']==latest['revision'] and
        not any(e['turn']>validated['turn'] and e.get('revision')!=validated['revision'] for e in events if 'revision' in e))
    report=None
    if current_validated:
        report=bind(ws/'build/compile_report.json')
        if read(report).get('status')!='success':raise ValueError('No successful compiler result')
    else:
        # A terminal transport error can precede the author's first validation
        # or follow a fully committed code edit. Preserve that exact draft,
        # never claim a compiled result or consume a partial answer/tool call.
        if any(e.get('record_type') in ('provider.response.completed','provider.tool.completed')
               and e.get('turn',-1)>=latest['turn'] for e in events):
            raise ValueError('The interrupted decision has an unresolved completed tool or response')
        previous=next((e for e in reversed(events) if e.get('record_type')=='provider.tool.completed'),None)
        if previous is not None and (previous.get('revision')!=latest['revision'] or previous.get('turn',-1)>=latest['turn']):
            raise ValueError('The last completed draft tool has a different revision')
    remaining=vend['harness']['max_turns']-latest['turn']
    if remaining<=0:raise ValueError('Previous author exhausted its allotted turns')
    new=deepcopy(old)
    new['profile']=list(old['profile'])
    new['profile'][new['profile'].index('--max-turns')+1]=str(remaining)
    refs={'failed_provider':failed_author,'event_trace':bind(trail),
          'original_inputs':bind(run/'approved_inputs/manifest.json')}
    if current_validated:
        refs.update(last_compiler_report=report,validated_urdf=bind(ws/'build/model.urdf'))
    if feedback: 
        read(feedback); refs['installed_counterexample']=feedback
    new['files']['pair/parent_model.py']=bind(ws/'model.py')
    for name,row in refs.items():new['files']['pair/'+name+('.jsonl' if name=='event_trace' else '.urdf' if name=='validated_urdf' else '.json')]=row
    # Meshes produced by the old author are reproducible derivatives. Rebind them
    # by hash for private copy-on-write use in the new, otherwise clean workspace.
    assets={}
    for path in sorted((ws/'assets').rglob('*')):
        if not path.is_file() or '.cadquery_cache' in path.parts:continue
        if not path.resolve().is_relative_to(ws/'assets'):raise ValueError('Authored asset escaped prior workspace')
        assets[path.relative_to(ws).as_posix()]=bind(path)
    new['resume_assets']=assets
    new['notes']['author_continuation']=dict(original_run=rid,validated_revision=latest['revision'] if current_validated else None,
        validation_turn=validated['turn'] if current_validated else None,interrupted_turn=latest['turn'],remaining_turns=remaining,
        checkpoint_sha256=sig, stage=('retained validated code; independent installed-scene physics still required'
            if current_validated else 'retained committed author draft; no successful compiler or physical acceptance is asserted'),
        instruction='Continue the supplied exact author code and compare the source and existing pair evidence. Validate through the ordinary SDK tools and call finish_reconstruction only if justified. Retain all original constraints.')
    obs=run/'upstream/image_observation/manifest.json'
    if obs.is_file():
        new['retained_observation']=bind(obs);new['retained_observation_inputs']=bind(run/'approved_inputs/manifest.json')
    return new


def restore_assets(workspace,packet):
    import hashlib
    import os
    from tempfile import NamedTemporaryFile
    for rel,ref in packet.get('resume_assets',{}).items():
        path=Path(rel)
        if path.is_absolute() or path.parts[:1]!=('assets',) or '..' in path.parts:
            raise ValueError('Invalid author asset path')
        src=Path(ref['path']).resolve(strict=True)
        if not src.is_relative_to(ROOT/'reconstruction_author_runs'):
            raise ValueError('Prior author asset changed')
        dest=(workspace.root/path).resolve()
        if not dest.is_relative_to(workspace.root.resolve()/'assets'):raise ValueError('Invalid author destination')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and digest(dest)!=ref['sha256']:raise ValueError('A different author asset is already staged')
        if dest.exists():
            continue
        with NamedTemporaryFile(dir=dest.parent,delete=False) as out:
            tmp=Path(out.name)
            try:
                sig=hashlib.sha256()
                with src.open('rb') as source:
                    while block:=source.read(1024*1024):
                        sig.update(block)
                        out.write(block)
                if sig.hexdigest()!=ref['sha256']:
                    raise ValueError('Prior author asset changed')
                out.flush()
                os.fsync(out.fileno())
                try:
                    os.link(tmp,dest)
                except FileExistsError:
                    if digest(dest)!=ref['sha256']:
                        raise ValueError('Concurrent asset staging conflict')
            finally:
                tmp.unlink(missing_ok=True)
