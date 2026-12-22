"""Continue an unanswered context-overflow request without replaying tools.

This is explicitly a new request representation, not an exact transport retry.
The stage owner must restore and bind all tool state before calling session.run.
Completed substantive answers and consumed logical rounds remain immutable.
"""
from pathlib import Path
import json
import os
from urllib.parse import urlsplit

from agent_retarget import decision_call
from agent_retarget.rgbd.visual_evidence import digest


def local_rounds(session, *, reverse=False):
    """Order recorded round directories numerically. Ignore incomplete archival names."""
    ranked = []
    for path in Path(session).glob('round_*'):
        suffix = path.name[6:]
        if suffix.isascii() and suffix.isdecimal() and suffix == f'{int(suffix):03d}':
            ranked.append((int(suffix), path))
    return [path for _, path in sorted(ranked, reverse=reverse)]


def local_round_files(session, relative, *, reverse=False):
    for folder in local_rounds(session, reverse=reverse):
        p = folder / relative
        if p.is_file():
            yield p


def round_folders(session, numbers):
    """Locate rounds for one audit, validating the inherited manifest before its first use."""
    session = Path(session).resolve()
    inherited = None
    for number in numbers:
        path = session / f'round_{number:03d}'
        if path.is_dir():
            yield path
            continue
        if inherited is None:
            receipt = session / 'CONTINUATION.json'
            if not receipt.is_file():
                raise ValueError('Original logical round is absent')
            value = json.loads(receipt.read_bytes())
            for filename, signature in value['input_sha256'].items():
                if digest(filename) != signature:
                    raise ValueError('Inherited session evidence changed')
            inherited = value['prior_round_sources']
        if str(number) not in inherited:
            raise ValueError(f'No retained original round {number}')
        yield Path(inherited[str(number)])


def round_folder(session, number):
    return next(round_folders(session, [number]))


def retained_guidance(prior_session, role, output, *, historical_evidence=None):
    """Use the same role guidance originally dispatched, including on-demand skill indexes."""
    session=Path(prior_session).resolve()
    original=json.loads((session/'CONTEXT.json').read_bytes()).get('library_guidance')
    if not isinstance(original,dict) or original.get('role')!=role:
        raise ValueError('No retained role guidance in the original stage context')
    ledgers=sorted(session.glob('round_*/model/call.json'))
    if not ledgers:
        raise ValueError('No model request to corroborate the original role guidance')
    for path in ledgers:
        inp=path.parent/'input.json'
        if (digest(inp)!=json.loads(path.read_bytes())['input_sha256'] or
                json.loads(inp.read_bytes())['context'].get('library_guidance')!=original):
            raise ValueError('Dispatched requests disagree with the retained role guidance')
    for path in (session.parent/'LIBRARY_GUIDANCE.json',Path(output)/'LIBRARY_GUIDANCE.json'):
        if path.exists() and json.loads(path.read_bytes())!=original:
            raise ValueError('Retained library guidance changed')
    return original


def issued_refinement_limit(session, state, initial_limit, read):
    """Recover only host-issued continuous batches from this exact failed session."""
    from .session import REFINEMENT_ROUND_BATCH

    limit = initial_limit
    issued = state.get('active_logical_round_limit', limit)
    if issued == limit:
        return limit
    if (type(issued) is not int or issued < limit
            or state['stage'] not in ('reference', 'reference.native_operation')):
        raise ValueError('Unexpected continuous refinement limit for this stage')
    # The normal host emits one receipt when it reaches the preceding round limit.
    # Request-capped early extensions need their own verified request history.
    while limit < issued:
        path = session / f'ROUND_EXTENSION_{limit:03d}.json'
        if not path.is_file():
            raise ValueError(f'Missing issued continuous refinement receipt at round {limit}')
        row = read(path)
        calls = row.get('previous_model_calls')
        signature = row.get('original_session_sha256')
        if (row.get('kind') != 'continuous_refinement' or row.get('start_round') != limit
                or row.get('previous_limit') != limit or row.get('additional_rounds') != REFINEMENT_ROUND_BATCH
                or limit > len(state['rounds']) or type(calls) is not int
                or not limit <= calls <= state['model_calls'] or row.get('completed_programs_replayed') is not False
                or not isinstance(signature, str) or len(signature) != 64
                or any(c not in '0123456789abcdef' for c in signature)):
            raise ValueError(f'Invalid continuous refinement receipt at round {limit}')
        limit += REFINEMENT_ROUND_BATCH
    if limit != issued:
        raise ValueError('The recorded continuous batches disagree with the active round limit')
    return limit


def prepare(prior_session, *, stage, context, tools, output_schema, policy, images,
            engineering=None, maximum_transport_retries=None):
    prior_session = Path(prior_session).resolve()
    evidence = {}

    def read(path):
        path = Path(path)
        evidence[str(path)] = digest(path)
        return json.loads(path.read_text())

    state = read(prior_session / 'SESSION.json')
    if state['stage'] != stage or state['status'] != 'infrastructure_or_transport_error':
        raise ValueError('Continuation requires a terminated failure in the same stage')
    history = state['rounds']
    if any(r['round'] != i or r['accepted_by_host'] for i, r in enumerate(history)):
        raise ValueError('Only unaccepted, consecutive original rounds may continue')
    previous = read(prior_session / 'SESSION_POLICY.json')
    if any(previous.get(k) != value for k, value in policy.items() if k != 'package_source_sha256'):
        raise ValueError('Continuation cannot increase logical rounds or alter stage budgets')
    issued_limit = policy['max_rounds']
    if engineering is not None and len(history) >= issued_limit:
        issued_limit = issued_refinement_limit(prior_session, state, issued_limit, read)
    if len(history) >= issued_limit:
        raise ValueError('No original logical rounds remain')
    original_context = read(prior_session / 'CONTEXT.json')
    engineering_record=None;context_changes=set()
    if engineering is not None:
        authorization=read(engineering)
        if (authorization.get('kind')!='host_engineering_continuation'
                or Path(authorization['prior_session']).resolve()!=prior_session
                or authorization['prior_session_sha256']!=evidence[str(prior_session/'SESSION.json')]):
            raise ValueError('Engineering continuation needs its exact prior-session host authorization')
        from .session import implementation_identity
        original_package=Path(authorization['original_package']).resolve()
        if (previous.get('package_source_sha256') != policy['package_source_sha256']
                or authorization['new_package_source_sha256'] != policy['package_source_sha256']
                or implementation_identity() != policy['package_source_sha256']
                or original_package != Path(__file__).resolve().parent.parent
                or authorization['allowed_changed_files']):
            raise ValueError('In-role recovery requires this same runtime and unchanged scientific inputs.')
        science=authorization['scientific_input_sha256']
        if not science:raise ValueError('Engineering continuation needs original scientific input bindings')
        for filename,signature in science.items():
            if digest(filename)!=signature:raise ValueError('Frozen scientific input changed')
            evidence[filename]=signature
        restored=authorization['state_restoration'];restoration=read(restored['path'])
        if evidence[str(Path(restored['path']))]!=restored['sha256']:
            raise ValueError('Tool-state restoration receipt changed')
        if (restoration.get('completed_tools_replayed') is not False
                or restoration.get('original_answers_redrawn') is not False):
            raise ValueError('Restoration must retain completed tool effects and answers without replay')
        for filename,signature in restoration['input_sha256'].items():
            if digest(filename)!=signature:raise ValueError('Restored tool-state evidence changed')
            evidence[filename]=signature
        context_changes=set(authorization.get('context_changed_keys',[]))
        protected_context={'prompt','source_id','source_kind','original_reference','task',
            'mutable_objects','read_only','output_contract','scope','model_allocation','maximum_total_model_calls',
            'geometry_contract','reference_authority','protocol','physics','initial_state','score','seed'}
        if context_changes & protected_context:raise ValueError('Engineering continuation cannot alter task, scientific authority or model allocation')
        route={}
        for name in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy'):
            value=os.environ.get(name)
            if value:
                parsed=urlsplit(value)
                route[name]=dict(scheme=parsed.scheme,host=parsed.hostname,port=parsed.port,
                    authentication_present=bool(parsed.username or parsed.password))
        engineering_record=dict(authorization=str(Path(engineering).resolve()),
            authorization_sha256=evidence[str(Path(engineering))],
            changed_files={},
            original_package=str(original_package),scientific_inputs_unchanged=True,
            state_restoration=restored,context_changed_keys=sorted(context_changes),
            proxy_environment=route,no_proxy={k:os.environ.get(k) for k in ('NO_PROXY','no_proxy')},
            network_health_claimed=False,exact_resume=False)
        engineering_record['context_changes']={key:dict(
            before=original_context.get(key),after=context.get(key)) for key in sorted(context_changes)}
    # These are explicit interface additions, not edits to the original task,
    # robot, initial state, physical settings or observation budgets.
    additions = {'library_guidance', 'execution_continuation'}
    if ({k:v for k,v in context.items() if k not in additions|context_changes} !=
            {k:v for k,v in original_context.items() if k not in additions|context_changes}):
        raise ValueError('Original stage context changed')
    if read(prior_session / 'OUTPUT_CONTRACT.json') != output_schema:
        raise ValueError('Stage output contract changed')
    original_tools = read(prior_session / 'TOOLS.json')
    without_history = lambda rows: [r for r in rows if r['name'] != 'read_history']
    additions=authorization.get('public_tool_additions',[]) if engineering_record is not None else []
    old=without_history(original_tools);current=without_history(tools)
    if (not isinstance(additions,list) or any(not isinstance(row,dict)
            or set(row)!={'name','description','arguments','returns'} for row in additions)):
        raise ValueError('Explicit capability additions require complete original-format public tool contracts')
    names=[row['name'] for row in additions]
    if (len(set(names))!=len(names) or set(names)&{r['name'] for r in original_tools}
            or 'read_history' in names):
        raise ValueError('Capability additions cannot replace or duplicate an existing tool')
    if (old != [row for row in current if row['name'] not in names]
            or additions != [row for row in current if row['name'] in names]):
        raise ValueError('Continuation cannot change original public tool capabilities')
    if engineering_record is not None and additions:
        engineering_record['public_tool_additions']=additions
    failed = prior_session / f'round_{len(history):03d}' / 'model'
    if (failed / 'decision.json').exists() or (failed.parent / 'program').exists():
        raise ValueError('A substantive answer or executed program cannot be redrawn')
    error = read(failed / 'error.json')
    try:
        code = json.loads(error['raw_response'])['error']['code']
    except (KeyError, TypeError, json.JSONDecodeError):
        code = None
    if code != 'context_length_exceeded' or decision_call.retry_kind(failed) != 'provider_rejection':
        bound=authorization.get('bounded_output_continuation') if engineering_record is not None else None
        sealed = authorization.get('sealed_commentary_continuation') if engineering_record is not None else None
        partial = authorization.get('partial_final_continuation') if engineering_record is not None else None
        if sum(item is not None for item in (sealed, bound, partial)) > 1:
            raise ValueError('Choose one exact original interruption type')
        if sealed is not None or partial is not None:
            from .retained_commentary import sealed_commentary_receipt
            if (sealed is not None and stage != 'reference.native_operation') or len(history) >= issued_limit:
                raise ValueError('No authorized native logical round remains for public commentary continuation')
            fragment = sealed_commentary_receipt(failed, partial_final=partial is not None)
            checksum = 'partial_final_sha256' if partial is not None else 'public_commentary_sha256'
            expected = {key: fragment[key] for key in ('request_uid','stream_sha256',checksum)}
            if (partial if partial is not None else sealed) != expected:
                raise ValueError('Continuation must bind the exact original interrupted request, stream and public text digest')
            evidence.update(fragment.pop('evidence_sha256'))
            engineering_record['partial_response_fragment'] = fragment
        elif bound is not None:
            from .retained_output_limit import output_limit_fragment
            if stage!='reference.scene_review' or state['model_calls']>=policy['max_rounds']:
                raise ValueError('No bounded independent scene-review request remains')
            fragment=output_limit_fragment(failed)
            expected={k:fragment[k] for k in ('request_uid','stream_sha256','final_text_sha256')}
            if bound!=expected:
                raise ValueError('Continuation must name the exact original request, terminal stream and final fragment')
            for path in (failed/'stream_events.json',failed/'requests'/(fragment['request_uid']+'.json'),
                         failed/'dispatch_targets'/(fragment['request_uid']+'.json'),failed/'ATTACHED_IMAGES.json'):
                evidence[str(path)]=digest(path)
            engineering_record['partial_response_fragment']=fragment
        elif engineering_record is None or decision_call.retry_kind(failed)!='empty_transport':
            raise ValueError('Continuation needs an unanswered context rejection or an explicitly bound engineering failure')
    failed_call = read(failed / 'call.json')
    if engineering_record is not None:
        engineering_record['prior_transport']={k:failed_call.get(k) for k in (
            'provider','base_url','model','status','network_dispatch','request_uid')}
    for name, field in [('input.json','input_sha256'), ('schema.json','schema_sha256'),
                        ('prompt.txt','prompt_sha256'), ('api_schema.json','api_schema_sha256')]:
        path = failed / name
        if digest(path) != failed_call[field]:
            raise ValueError('Original rejected request changed')
        evidence[str(path)] = digest(path)
    actual_images=[dict(handle=r['image_handle'],sha256=r['image_sha256']) for r in images]
    prior_images=failed_call.get('evidence_images', [])
    if engineering_record is not None:
        same_images=({r['handle']:r['sha256'] for r in actual_images}=={r['handle']:r['sha256'] for r in prior_images})
    else:same_images=prior_images==actual_images
    if not same_images:
        raise ValueError('Continuation must retain the original attached observations')
    origins = {}
    for i, folder in enumerate(round_folders(prior_session, range(len(history)))):
        row = history[i]
        model, program = folder / 'model', folder / 'program'
        ledger = read(model / 'call.json')
        decision=decision_call.audit_provenance(model, ledger)
        for filename in ('decision.json','response.json','raw_response.txt','response_retention.json'):
            if (model/filename).is_file():evidence[str(model/filename)]=digest(model/filename)
        result = read(program / 'RESULT.json')
        if (result != row['execution'] or decision['program'] != row['program']
                or (program / 'program.py').read_text() != row['program']
                or digest(program / 'program.py') != result['program_sha256']):
            raise ValueError('Original answer/program/tool history disagrees')
        for path in (program/'program.py', program/'CONTEXT.json', program/'OUTPUT_CONTRACT.json'):
            evidence[str(path)] = digest(path)
        if (evidence[str(program/'CONTEXT.json')] != result['context_sha256'] or
                evidence[str(program/'OUTPUT_CONTRACT.json')] != result['output_contract_sha256']):
            raise ValueError('Original executed program contract changed')
        origins[str(i)] = str(folder)
    receipt = dict(kind='explicit_context_representation_continuation', prior_session=str(prior_session),
        prior_round_sources=origins, input_sha256=evidence, start_logical_round=len(history),
        maximum_logical_rounds=issued_limit, remaining_logical_rounds=issued_limit-len(history),
        old_request_replayed=False, substantive_answers_redrawn=False, completed_tools_replayed=False,
        old_package_source_sha256=previous.get('package_source_sha256'),
        new_package_source_sha256=policy['package_source_sha256'],
        prior_model_calls=state['model_calls'], prior_wall_s=state['wall_s'],
        numerical_state_verification_owner='Stage host; this receipt verifies the model/program session only')
    if maximum_transport_retries is not None:
        transport=read(prior_session/'TRANSPORT_POLICY.json')
        if transport['maximum_extra_requests_per_logical_round']!=maximum_transport_retries:
            raise ValueError('Continuation cannot change automatic transport retry allocation')
    if engineering_record is not None:
        receipt.update(kind='explicit_host_engineering_continuation',engineering=engineering_record)
    return state, receipt


def restore_bound_workbench(original, destination, pins):
    """Keep a private writable namespace and link sealed case payloads on the same filesystem."""
    from shutil import copy2
    from tempfile import TemporaryDirectory

    original = Path(original).resolve()
    destination = Path(destination)
    signed = {}
    for name, signature in pins.items():
        path = Path(name).resolve()
        if original in path.parents:
            if signed.setdefault(path, signature) != signature:
                raise ValueError('Conflicting signatures for one original workbench file')

    if not original.is_dir():
        if signed:
            raise ValueError('Original signed workbench is missing')
        return
    if destination.exists():
        raise FileExistsError(destination)
    found = set()
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp)/'workbench'
        staged.mkdir()
        proved = {}
        payloads = {}
        for path in original.rglob('*'):
            rel = path.relative_to(original)
            target = staged/rel
            if path.is_dir():
                if path.is_symlink():
                    raise ValueError(f'Unbound directory alias in retained workbench: {rel}')
                target.mkdir(parents=True, exist_ok=True)
                continue
            if path.is_symlink():
                raise ValueError(f'Unbound file alias in retained workbench: {rel}')
            found.add(path)
            signature = signed.get(path)
            if not signature or not path.is_file():
                raise ValueError(f'Workbench restoration requires the original signed file: {rel}')
            parts = rel.parts
            frozen = (parts[0] == 'input_cache' or (parts[0]=='mounted_artifacts' and path.name=='data')
                      or (len(parts)>3 and parts[0]=='jobs' and parts[2] in ('inputs','artifacts','code')))
            target.parent.mkdir(parents=True, exist_ok=True)
            if len(parts)>3 and parts[0]=='workflows' and parts[2] in ('inputs','code'):
                from .sealed_workbench import closed_workflow
                frozen = closed_workflow(original, parts)
            if frozen:
                if parts[0] == 'jobs' and not (original/'jobs'/parts[1]/'RESULT.json').is_file():
                    raise ValueError(f'Restore the original command completion before reusing its payload: {rel}')
                from .sealed_workbench import link_payload
                if not link_payload(path.resolve(strict=True), target):
                    copy2(path, target)
                st = target.stat()
                key = (st.st_dev, st.st_ino)
                if key in proved and proved[key] != signature:
                    raise ValueError(f'Conflicting signed identities for workbench payload {rel}')
                proved[key] = signature
                payloads[key] = target
            else:
                copy2(path, target)
                if digest(target) != signature:
                    raise ValueError(f'Writable workbench state changed while restoring {rel}')
        if found != set(signed):
            raise ValueError('The retained workbench is missing signed files')
        if any(digest(path) != proved[key] for key,path in payloads.items()):
            raise ValueError('A sealed workbench payload changed before publication')
        staged.rename(destination)



def restore_scene_owner_workbench(original, destination):
    """Atomically restore a writable workbench while sharing sealed inputs."""
    from shutil import copy2, copytree
    from tempfile import TemporaryDirectory

    original, destination = Path(original), Path(destination)
    cache = original/'input_cache'
    snapshots = {}
    if cache.is_dir() and not cache.is_symlink():
        for path in cache.iterdir():
            if (len(path.name) == 64 and all(c in '0123456789abcdef' for c in path.name)
                    and path.is_file() and not path.is_symlink()):
                stat = path.stat()
                snapshots[(stat.st_dev, stat.st_ino)] = path.name

    proved = {}
    terminal_jobs = {}
    mount_receipts = {}
    shared = {}

    def read_receipt(path):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def declared_payload(relative):
        # Old workbenches can have a private, byte-identical copy of a
        # sealed input rather than the cache inode. Keep the signed job
        # binding authoritative; do not turn it into another physical copy.
        if len(relative) >= 4 and relative[0] in ('jobs','workflows'):
            branch, handle = relative[:2]
            job = (branch, handle)
            if job not in terminal_jobs:
                folder = original / branch / handle
                result = read_receipt(folder / 'RESULT.json')
                finished = result.get('status') in (
                    'completed', 'failed', 'timed_out', 'missing_result', 'infrastructure_error')
                if branch == 'workflows':
                    finished = result.get('status') in ('completed','needs_attention','succeeded','failed','timed_out')
                terminal_jobs[job] = (read_receipt(folder / 'REQUEST.json'), result) if finished else ({}, {})
            request, result = terminal_jobs[job]
            name = '/'.join(relative[3:])
            if relative[2] in ('inputs', 'code'):
                bindings = request.get(relative[2], {})
                record = bindings.get(name, {}) if isinstance(bindings, dict) else {}
                if isinstance(record, dict):
                    return record.get('sha256'), record.get('bytes')
            elif branch == 'jobs' and relative[2] == 'artifacts':
                bindings = result.get('artifact_sha256', {})
                if isinstance(bindings, dict):
                    return bindings.get(name), None
        elif len(relative) == 3 and relative[0] == 'mounted_artifacts' and relative[2] == 'data':
            mount = relative[1]
            if mount not in mount_receipts:
                mount_receipts[mount] = read_receipt(original / 'mounted_artifacts' / mount / 'RECEIPT.json')
            record = mount_receipts[mount]
            return record.get('sha256'), record.get('bytes')
        return None, None

    def save_file(source, target):
        relative = Path(source).relative_to(original).parts
        # A quota-interrupted legacy copy can contain zero-byte receipts.
        # Preserve them in the original archive and never mount them as indexes.
        control = (relative in (('SCENE_CANDIDATE_INPUTS.json',), ('IMAGES.json',))
                   or (len(relative) == 3 and relative[0] == 'jobs'
                       and relative[2] in ('REQUEST.json', 'RESULT.json', 'WORKER.json'))
                   or (len(relative) == 3 and relative[0] == 'mounted_artifacts'
                       and relative[2] == 'RECEIPT.json'))
        if control and Path(source).stat().st_size == 0:
            return target
        cached_input = (relative[0] == 'input_cache' or
                        (len(relative) >= 4 and relative[0] == 'jobs'
                         and relative[2] in ('inputs', 'code')))
        signature, size = declared_payload(relative)
        if cached_input or signature:
            stat = Path(source).stat()
            if type(size) is int and stat.st_size < size and relative[0]=='jobs' and relative[2]=='inputs':
                from .sealed_workbench import intact_origin_input, restore_payload
                original_job = intact_origin_input(original, source, signature, digest, size)
                if original_job is not None:
                    complete, checked = original_job
                    if restore_payload(complete, target, signature, shared, digest):
                        bound = Path(target).stat()
                        if ((bound.st_dev, bound.st_ino) == (checked.st_dev, checked.st_ino)
                                and bound.st_size == checked.st_size and bound.st_mtime_ns == checked.st_mtime_ns):
                            return target
                        if digest(target) != signature:
                            raise ValueError('Original job input changed while being restored')
                        return target
            identity = (stat.st_dev, stat.st_ino)
            if signature is None and cached_input:
                signature = snapshots.get(identity)
            if (isinstance(signature, str) and len(signature) == 64
                    and all(c in '0123456789abcdef' for c in signature)
                    and (size is None or size == stat.st_size)):
                key = (*identity, signature)
                if key not in proved:
                    proved[key] = digest(source) == signature
                if proved[key]:
                    from .sealed_workbench import restore_payload
                    if restore_payload(source, target, signature, shared, digest):
                        return target
        return copy2(source, target)

    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory)/'workbench'
        copytree(original, staged, copy_function=save_file, symlinks=True)
        staged.rename(destination)
