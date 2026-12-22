"""Preserve case work and publish only methods selected by the delivering owner."""
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from agent_retarget.common import atomic_text, dump
from .case_workbench import file_hash, relative_path
from .program import Tool, ToolFeedbackError


def checked_predecessors(root, request, predecessors):
    """Resolve explicitly assigned histories of the same signed experiment."""
    scope_keys = ('source_manifest_sha256', 'reference_sha256', 'first_native_reference_sha256',
                  'kinematic_delivery')
    if not all(request.get(key) for key in scope_keys):
        if predecessors:
            raise ValueError('Workbench continuation requires a signed kinematic delivery.')
        return []
    def case_workspace(path):
        for candidate in path.parents:
            if (candidate/'owner.lock').is_file() and (candidate.parent/'BATCH.json').is_file():
                return candidate
        return None

    def same_reissued_delivery(previous):
        from agent_retarget.common import verified_digest

        current=request['kinematic_delivery']
        original=previous.get('kinematic_delivery')
        def checked(receipt):
            path=Path(receipt['path'])
            if verified_digest(path)!=receipt['sha256']:
                raise ValueError('Changed same-case kinematic receipt.')
            return json.loads(path.read_bytes())
        a=checked(current)
        if not original or a.get('prior_same_scene_kinematics')!=original:
            return False
        b=checked(original)
        if (a['prepared']!=b['prepared'] or a['prepared_sha256']!=b['prepared_sha256']
                or a['prelude_input']['sha256']!=request['reference_sha256']
                or b['prelude_input']['sha256']!=previous['reference_sha256']
                or a['source_task_card']!=b['source_task_card']):
            return False
        src_before,src_now=map(checked,(b['prelude_input'],a['prelude_input']))
        audit_keys={'input_sha256','scene_review'}
        old={key:value for key,value in src_before.items() if key not in audit_keys}
        current={key:value for key,value in src_now.items() if key not in audit_keys}
        review_files={src_before['scene_review'],src_now['scene_review']}
        hashes_before={key:value for key,value in src_before['input_sha256'].items() if key not in review_files}
        hashes_now={key:value for key,value in src_now['input_sha256'].items() if key not in review_files}
        return old==current and hashes_before==hashes_now

    histories = []
    for folder in dict.fromkeys(Path(path).resolve(strict=True) for path in predecessors):
        common=case_workspace(root)
        if folder==root or (folder.parent!=root.parent and (common is None or case_workspace(folder)!=common)):
            raise ValueError('Choose an explicit predecessor in the same native case workspace.')
        predecessor = folder/'NATIVE_DYNAMICS_INPUT.json'
        previous = json.loads(predecessor.read_bytes())
        differs=any(previous.get(key)!=request[key] for key in scope_keys)
        same_motion=all(previous.get(key)==request[key] for key in ('source_manifest_sha256','first_native_reference_sha256'))
        if differs and not (same_motion and same_reissued_delivery(previous)):
            raise ValueError('The predecessor uses a different source, scene, or kinematic delivery.')
        session = folder/'operation_cycle/session'
        if not session.is_dir() or not session.resolve().is_relative_to(folder):
            raise ValueError('The predecessor has no native owner session.')
        histories.append(dict(session=str(session), input_sha256=file_hash(predecessor)))
    return histories


def carry_workbench(bench, histories):
    """Give the successor a private editable copy and access to sealed command snapshots."""
    from .case_workbench import CaseWorkbench

    if not histories:
        return
    receipt = bench.root/'PREDECESSORS.json'
    if receipt.is_file():
        if json.loads(receipt.read_bytes()) != histories:
            raise ValueError('The case workbench predecessors changed on resume.')
        return
    bench.work.mkdir(parents=True, exist_ok=True)
    methods = {}
    for history in histories:
        old_root = Path(history['session'])
        old = CaseWorkbench(old_root, dict, dict, dict)
        origin = old_root.parents[1].name
        if old.work.is_dir():
            for source in sorted(old.work.rglob('*')):
                if source.is_symlink() or not source.is_file():
                    continue
                name = source.relative_to(old.work)
                if name.parts[0] == 'retained':
                    continue  # Earlier sessions have their own explicit provenance.
                target = relative_path(bench.work, Path('retained')/origin/name)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=target.parent) as pending:
                        staged = Path(pending)/target.name
                        shutil.copyfile(source, staged)
                        if file_hash(source) != file_hash(staged):
                            raise ValueError(f'Predecessor file changed during transfer: {name}')
                        staged.replace(target)
        saved = old_root/'CASE_SKILLS.json'
        if saved.is_file():
            for name, versions in json.loads(saved.read_bytes()).items():
                alias = name if name not in methods or methods[name] == versions else f'{origin}/{name}'
                methods[alias] = versions
    saved = bench.root.parent/'CASE_SKILLS.json'
    if methods and not saved.exists():
        dump(saved, methods)
    dump(receipt, histories)


def project_skill_root():
    from .library_catalog import root_for
    here = Path(__file__).resolve()
    for project in here.parents:
        if project.name == 'infra' and project.parent != project:
            selected = root_for(project.parent, None)
            return selected
    return None

def promotion_methods():
    root = project_skill_root()
    if root is None:
        return {}
    from .library_catalog import bulk
    packed=bulk(root.parent/'task-experiences',1)
    if packed is not None:return packed
    try:version=root.stat().st_mtime_ns
    except OSError:return {}
    return dict(_promotion_catalog(root,version))

@lru_cache(maxsize=4)
def _promotion_catalog(root, version):
    entries = {}
    for record in sorted(root.glob('*/PROVENANCE.json')):
        try:
            value = json.loads(record.read_bytes())
            if value['schema'] == 'dex-workbench-skill-v1' and record.parent.name == value['id']:
                from .library_closeout import method_visible
                if not method_visible(root.parent/'task-experiences','workbench:'+value['id']):continue
                entries['workbench:'+value['id']] = (record.parent, value)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return entries


def _promotion_files(folder, value):
    skill = folder/'SKILL.md'
    if file_hash(skill) != value['skill_sha256']:
        raise ToolFeedbackError('The reusable Skill documentation differs from its recorded digest.')
    scripts = {name:relative_path(folder/'scripts', name) for name in value['code']}
    if any(file_hash(path) != value['code'][name]['sha256'] for name,path in scripts.items()):
        raise ToolFeedbackError('Published workbench code differs from the tested snapshot.')
    return skill, scripts


def published_code(reference, *, require_script=False):
    from .library_jobs import Bound, paths, published
    if isinstance(reference,Bound):return paths(reference.files)
    if reference.startswith('task-code:'):
        return published(reference,require_script)
    # The ID is the existing library index key, not a filesystem selector.
    # All published code and doc identities are checked before either reading
    # source or mounting it under /code in an ordinary command.
    name,separator,script=reference.partition('/')
    from .library_jobs import exact
    pair=exact(name)
    if pair is None:
        raise ToolFeedbackError('Use an exact published workbench: method ID from read_operation_method.')
    folder,value=pair
    _,scripts=_promotion_files(folder,value)
    if (value.get('source_job',{}).get('job') or value.get('source_job',{}).get('tool_evidence')) and (not scripts or '-c' in value.get('example_argv',[])[:6]):
        result=published(reference,require_script)
        if result:return result
    if separator:
        if script not in scripts:
            raise ToolFeedbackError('Use a published script path from the method code list.')
        scripts={script:scripts[script]}
    elif require_script and len(scripts)>1:
        raise ToolFeedbackError('Choose an exact /script suffix for '+name+': '+', '.join(sorted(scripts)[:12]))
    if not scripts:
        raise ToolFeedbackError('This published method has no executable source.')
    return scripts,{key:value['code'][key]['sha256'] for key in scripts}


def read_project_skill(name, start_line):
    from .library_jobs import exact
    pair=exact(name)
    if not pair:raise ToolFeedbackError('Choose an exact published method from this stage.')
    folder, value = pair
    try:
        skill, _ = _promotion_files(folder, value)
    except (OSError, ValueError) as error:
        raise ToolFeedbackError(str(error)) from error
    lines = skill.read_text().splitlines()
    stop = start_line - 1 + 60
    from .library_jobs import describe
    reply=dict(name=name, skill=value['name'], guidance='\n'.join(lines[start_line-1:stop]),
                when=value['applicability'], start_line=start_line,
                next_line=stop+1 if stop<len(lines) else None, code=value['code'],
                example_argv=value['example_argv'], recheck=value['recheck'],
                source_job=value['source_job'],transfer=value.get('transfer'),declared_outputs=value.get('declared_outputs',[]),
                **({'transfer_card':value['transfer']} if value.get('transfer') else {}),
                **(dict(next_tool='run_case_skill',code_mounts=dict(code_files=[name],
                        read={script:name+'/'+script for script in value['code']})) if value['code'] else
                   dict(invoke='Apply the procedure using its named native evidence tools on the current candidate.')))

    return describe(reply,(folder,value))


def invocation_roles(template):
    # Use the actual CLI flag names as concise role keys. A multi-value flag
    # (e.g. two opposed pads) retains its ordering; no geometry is guessed.
    groups={};flag=None
    for arg in template:
        if arg.startswith('--'):
            flag=arg.removeprefix('--').replace('-','_')
        elif arg.startswith('<') and arg.endswith('>'):
            groups.setdefault(flag or arg,[]).append(arg)
    return {name:tuple(values) for name,values in groups.items()}


def bind_project_invocation(template, role_values=None, input_overrides=None, *, known_roles=None):
    """Expand owner choices and previously bound exact roles; never infer a physical decision."""
    values=dict(role_values or {});overrides=input_overrides or {}
    for key,slots in invocation_roles(template).items():
        if key in values and key not in slots:
            selected=values.pop(key)
            if len(slots)==1:
                selected=[selected]
            elif not isinstance(selected,list) or len(selected)!=len(slots):
                raise ToolFeedbackError(f'Provide {len(slots)} ordered values for {key}.')
            for slot,value in zip(slots,selected):
                if slot in values and values[slot]!=value:
                    raise ToolFeedbackError(f'Conflicting role values for {key}.')
                values[slot]=value
    for slot,val in (known_roles or {}).items():
        if slot in template:values.setdefault(slot,val)
    placeholders={x for x in template if isinstance(x,str) and x.startswith('<') and x.endswith('>')}
    unknown=set(values)-placeholders
    missing=placeholders-set(values)
    if unknown or missing:
        raise ToolFeedbackError(f'Provide the existing role_values only. Missing: {sorted(missing)}; unknown: {sorted(unknown)}.')
    mounts={x.removeprefix('/inputs/') for x in template if isinstance(x,str) and x.startswith('/inputs/')}
    if set(overrides)-mounts:raise ToolFeedbackError('Choose an input alias from the displayed Skill template.')
    argv=[]
    for arg in template:
        if arg in placeholders:
            value=values[arg]
            if 'separate argv values' in arg and isinstance(value,list):
                if not all(isinstance(x,str) for x in value):raise ToolFeedbackError('Separate argv values must be strings.')
                argv.extend(value)
            else:
                argv.append(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,separators=(',',':')))
        elif arg.startswith('/inputs/') and arg.removeprefix('/inputs/') in overrides:
            argv.append('/inputs/'+overrides[arg.removeprefix('/inputs/')].removeprefix('/inputs/'))
        else:argv.append(arg)
    return argv


def run_project_skill(bench,name,input_handles,reason,argv,phase_id,request=None,wait_s=0):
    from .library_jobs import exact
    pair=exact(name)
    if pair is None:raise ToolFeedbackError('Find a reusable workbench Skill with read_operation_method.')
    folder,value=pair
    try:
        _,scripts=_promotion_files(folder,value)
        if not scripts:raise ToolFeedbackError('This method has no executable script.')
        if argv is None:
            request=request or {}
            if set(request)-{'role_values','input_overrides','extra_argv'}:
                raise ToolFeedbackError('Supply role_values/input_overrides for the retained invocation.')
            argv=[*bind_project_invocation(value['example_argv'],request.get('role_values'),request.get('input_overrides'),
                     known_roles={'<current source phase>':phase_id} if phase_id else {}),*request.get('extra_argv',[])]
        elif request is not None:raise ToolFeedbackError('Choose saved invocation request or explicit argv.')
        explicit={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
        diagnostic=len(argv)>1 and (argv[1]=='-c' or '--help' in argv or '-h' in argv)
        literals=bench.available_script_inputs(argv,{} if diagnostic else scripts)
        handles=list(dict.fromkeys([*(input_handles or ()),*sorted(explicit|literals)]))
        shared={k:dict(method=name,sha256=value['code'][k]['sha256']) for k in scripts}
        if len(shared)>1:
            from .library_jobs import command_sources
            scripts=command_sources(argv,scripts,shared)
        return bench.launch(argv,handles,scripts,reason,value['timeout_s'],wait_s,phase_id,
            declared_outputs=[] if diagnostic else value['declared_outputs'],
            expected_code_digests={k:value['code'][k]['sha256'] for k in scripts},
            shared_code=shared)
    except (OSError,ValueError) as e:raise ToolFeedbackError(str(e)) from e


class _RetainedRetrospective(Tool):
    def invoke(self,args,kwargs):
        # The trace keeps the owner's exact authored list. The old writer
        # receives the same newline-separated text used by the current tool.
        args,kwargs=self.canonical_call(args,kwargs)
        walk=kwargs.get('walkthrough') if 'walkthrough' in kwargs else args[3] if len(args)>3 else None
        limits=walk.get('remaining_limits') if isinstance(walk,dict) else None
        if (isinstance(limits,list) and 0<len(limits)<=12 and
                all(isinstance(line,str) and line.strip() for line in limits)):
            walk=dict(walk,remaining_limits='\n'.join(limits))
            if 'walkthrough' in kwargs:kwargs=dict(kwargs,walkthrough=walk)
            else:args=[*args[:3],walk,*args[4:]]
        return super().invoke(args,kwargs)


def retrospective_tool(bench, terminal_result, *, method_feedback=False, probe_provenance=False, stage_delivery=None, native_evidence=False, transfer_metadata=False, task_experiences=False, task_origin=None, owner_confirm=None, defer_selection=False):
    if owner_confirm is None:owner_confirm=task_experiences
    def save(summary=None, reusable=None, method_feedback=None, walkthrough=None, task_memory=None, family_updates=None, confirmed_use=None):
        if owner_confirm:
            from . import library_closeout
            return library_closeout.save(bench,terminal_result,task_origin or {},stage_delivery,
                defer_selection=defer_selection,summary=summary,reusable=reusable,method_feedback=method_feedback,walkthrough=walkthrough,
                task_memory=task_memory,family_updates=family_updates,confirmed_use=confirmed_use)
        receipt = bench.root.parent/'CASE_RETROSPECTIVE.json'
        terminal=terminal_result()
        if not terminal or terminal.get('state')!='ready':
            raise ToolFeedbackError('First sign this stage in the original role. Use the accepted work and existing evidence in your closeout.')
        if task_experiences:
            from .library_catalog import _prepared,finish_retained,check_owner_mode
            from .task_experience import root_path
            check_owner_mode(root_path(),task_origin or {})
            pending=_prepared(receipt.parent)
            if pending is not None:
                return finish_retained(receipt.parent,pending,task_origin or {},terminal)
        previous=json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        if previous and not previous.get('publication_failures'):
            if task_experiences and not previous.get('protocol'):
                from .task_experience import root_path,canonical,digest
                from .library_catalog import retain
                origin=dict(task_origin or {},owner_session=str(bench.root.parent),
                            terminal_sha256=digest(canonical(terminal)),author='original_stage_owner')
                try:retain(root_path(),previous,origin)
                except (ValueError,KeyError,TypeError) as exc:
                    raise ToolFeedbackError(str(exc)) from exc
            return previous
        if not summary.strip():
            raise ToolFeedbackError('Summarize what changed the outcome and what belongs only to this case.')
        root = project_skill_root()
        promotions = list(previous.get('skills',[]))
        failures = {r['name']:r for r in previous.get('publication_failures',[])}
        for row in reusable:
            try:
                if root is None:raise ToolFeedbackError('This runtime has no installed project Skill library.')
                delivery=stage_delivery() if stage_delivery is not None else {}
                published=_publish(root, bench, row, **delivery)
                if published not in promotions:promotions.append(published)
                failures.pop(row['name'],None)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                failures[row['name']]=dict(name=row['name'],error=f'{type(error).__name__}: {error}')
        value = dict(status='recorded', summary=summary, skills=promotions)
        if failures:value['publication_failures']=list(failures.values())
        if method_feedback:
            value['method_feedback']=method_feedback
        # Older forms made walkthrough optional. Project the owner's own text
        # only. A missing limitation remains with the owner, never inferred.
        if task_experiences and task_memory is not None and walkthrough is None:
            limits='\n'.join(task_memory['avoid'])
            if limits.strip() and len(limits)<=8000:
                walkthrough=dict(problem=task_memory['scenario'],obstacles_and_attempts=task_memory['avoid'],
                    resolution=task_memory['takeaway'],remaining_limits=limits,
                    evidence=[*task_memory.get('code_jobs',()),*task_memory['breakthroughs']])
                value['walkthrough_from_task_memory']=True
        if walkthrough is not None:
            walkthrough_path=receipt.with_name('CASE_WALKTHROUGH.json')
            try:
                if not walkthrough_path.is_file():
                    dump(walkthrough_path, dict(schema='dex-owner-case-walkthrough-v1',
                         status='recorded_after_owner_signoff', **walkthrough))
                value['walkthrough']={'path':str(walkthrough_path),'sha256':file_hash(walkthrough_path)}
            except (OSError, ValueError, TypeError) as error:
                value['walkthrough_write_error']=f'{type(error).__name__}: {error}'
        elif previous.get('walkthrough'):
            value['walkthrough']=previous['walkthrough']
        if task_experiences:
            from .task_experience import root_path, publish_case, publish_guide, publish_task_code, canonical, digest
            task_root=root_path()
            origin=dict(task_origin or {},owner_session=str(bench.root.parent),
                        terminal_sha256=digest(canonical(terminal)),author='original_stage_owner')
            if previous.get('task_experience'):
                value['task_experience']=previous['task_experience']
            if task_memory is not None:
                try:
                    if walkthrough is None:raise ValueError('Task memory needs the same closeout case walkthrough.')
                    ids=[];code_errors=[]
                    for job in task_memory.get('code_jobs',[]):
                        try:
                            try:request,scripts,job_receipt=bench.reviewed_command(job)
                            except ToolFeedbackError:
                                from .library_closeout import _counterexample
                                if any(row.get('job')==job for row in reusable):raise
                                note=_counterexample(bench,job)
                                if not note:raise
                                value.setdefault('diagnostic_jobs',[]).append(note)
                                continue
                            result=json.loads((bench.job(job)/'RESULT.json').read_bytes())
                            code=publish_task_code(task_root,source_id=origin.get('source_id') or origin['owner_session'],job=job,
                                request=request,receipt=job_receipt,scripts=scripts,result=result,
                                note='Selected by original stage owner during closeout; adapt current geometry and control bindings.')
                            ids.append(code['id'])
                        except (OSError,ValueError,TypeError,KeyError) as error:
                            code_errors.append(dict(job=job,error=str(error)))
                    if value.get('diagnostic_jobs'):
                        # Preserve the original selection on the receipt. Only
                        # successful Jobs can be linked as reusable case code.
                        value['submitted_code_jobs']=task_memory['code_jobs']
                        excluded={item['job'] for item in value['diagnostic_jobs']}
                        task_memory=dict(task_memory,code_jobs=[j for j in task_memory['code_jobs'] if j not in excluded])
                    if ids:origin['task_code_ids']=ids
                    if code_errors:value['task_code_errors']=code_errors
                    value['task_experience']=publish_case(task_root,task=task_memory,walkthrough=walkthrough,
                        summary=summary,skills=promotions,origin=origin)
                except (OSError,ValueError,TypeError,KeyError) as error:
                    value['task_experience_write_error']=f'{type(error).__name__}: {error}'
            if family_updates:
                guides=[];errors=[]
                for guide in family_updates:
                    try:
                        if task_root is None:raise ValueError('Project task experience library is unavailable')
                        guides.append(publish_guide(task_root,guide,
                            current_case=(value.get('task_experience') or {}).get('id'),
                            known_methods=promotion_methods(),origin=origin))
                    except (OSError,ValueError,TypeError,KeyError) as error:
                        errors.append({'title':guide.get('title'),'error':str(error)})
                if guides:value['task_guides']=guides
                if errors:value['task_guide_write_errors']=errors
            # A retained tool has no confirmation field. Index only the
            # exact original submission, without creating a family update.
            from .library_catalog import retain
            try:
                if retain(task_root,value,origin,receipt=receipt):return value
            except (ValueError,KeyError,TypeError) as exc:
                raise ToolFeedbackError(str(exc)) from exc
        dump(receipt, value)
        return value

    field = dict(type='string', minLength=1, maxLength=8000)
    row = dict(type='object', additionalProperties=False, properties=dict(
        name=dict(type='string',pattern='^[a-z][a-z0-9-]{1,54}$'), job=dict(type='string',pattern='^[a-f0-9]{24}$'),
        applicability=field, method=field, recheck=field))
    row['required'] = list(row['properties'])
    if transfer_metadata:
        # Optional experience metadata, not a condition of stage delivery.
        # Older owner tool contracts and archived methods remain valid.
        short = dict(type='string',minLength=1,maxLength=500)
        terms = dict(type='array',maxItems=12,items=dict(type='string',minLength=1,maxLength=100))
        row['properties']['transfer'] = dict(type='object',additionalProperties=False,
            required=['mechanism','current_inputs','adaptation','validation','counterexample'],
            properties=dict(mechanism=short,current_inputs=terms,adaptation=short,validation=short,
                counterexample=short,search_terms=terms,dependencies=terms,
                kind=dict(enum=['construct','diagnose','validate','compose','negative'])))
    if probe_provenance:
        digest = dict(type='string',pattern='^[a-f0-9]{64}$')
        row['properties']['probe'] = dict(type='object',additionalProperties=False,
            required=['preflight_id','probe_id','phase_id','object_id'],
            properties=dict(preflight_id=digest,probe_id=digest,
                phase_id=dict(type='string',minLength=1,maxLength=120),
                object_id=dict(type='string',minLength=1,maxLength=120)))
        row['required'].remove('job')
        row['oneOf']=[dict(required=['job']),dict(required=['probe'])]
    if native_evidence:
        row['properties']['evidence']=dict(type='object',additionalProperties=False,
            required=['round_index','tool_index','tool_name'],properties=dict(
                round_index=dict(type='integer',minimum=0),tool_index=dict(type='integer',minimum=0),tool_name=field))
        row['required']=[k for k in row['required'] if k!='job']
        alternatives=[dict(required=['job']),dict(required=['evidence'])]
        if probe_provenance:alternatives.append(dict(required=['probe']))
        row['oneOf']=alternatives
    experience_fields={}
    if task_experiences:
        from .task_experience import schema
        task_schema,guide_schema=schema()
        experience_fields=dict(task_memory=task_schema,family_updates=dict(type='array',maxItems=3,items=guide_schema))
    form=_RetainedRetrospective if task_experiences and not owner_confirm else Tool
    original=form('record_case_retrospective',
        'After selecting the accepted action, record the decisive experiment and local limitations. '
        'Name the methods that changed your decision and the measured evidence, including useful counterexamples. '
        'For each generally useful tested diagnostic, write the observable trigger in applicability, a positive reusable procedure '
        'in method, and a counterexample plus the observation that distinguishes it in recheck. Use object, hand, material and phase roles; '
        'leave episode-specific offsets, IDs and timestamps in the source receipt. State the reusable goal, material roles, causal correction and counterexample even when the numerical offsets are case-specific; point to a tested native evidence tool when code itself is not portable. Use reusable=[] only if there is genuinely no transferable verified method, not merely because the old coordinates cannot be copied.'
        + (' Select a tested workbench job for runnable code, or a previous successful tool call by round_index, tool_index and tool_name for a transferable procedure. Give a genuine positive and counterexample; do not perform new physics in closeout.' if native_evidence else '')
        + (' Prefer transferable constructive physics methods, not just diagnostic scripts. Use transfer to name the underlying mechanism, current-input roles, how to solve/adapt, validation including downstream persistence, a measured counterexample/discriminator, and search terms/dependencies. Separate useful sub-methods (goal transformation, relative frames, force/moment/contact, coordinated control, release/hold) and composition; do not copy a case trajectory.' if transfer_metadata else '')
        + ' In the same closeout call, include walkthrough: the task, main obstacles and attempts, what finally resolved them, remaining limits and retained evidence IDs. It is a separate case-specific record, not a generic Skill and not a second review. No new simulations or additional closeout round.'
        + (' Also provide task_memory with multiple freely chosen facet/value tags (task, physical mechanism, failure, technique, hand/embodiment, object, phase, tools, or your own facet), exact decisive adjustments and coordination, evidence, dead ends, and a practical fast path next time. Preserve useful case-specific magnitudes, timings and tool calls in case memory; do not make them universal. Optionally set code_jobs to the handful of actually completed workbench jobs containing decisive original control-construction code. They are retained as concrete historical examples without copying replay inputs. If earlier similar task cases are already known, optionally supply family_updates: explicit case IDs (current is allowed), what better practice changed, a preferred sequence, existing method IDs, and any guide or family-specific skill replaced with reasons. Do not invent evidence or rerun a case just to merge. The new guide is preferred only for that family; old exact records remain readable. Use this same closeout, no extra approval.' if task_experiences else ''),
        save, dict(type='object', additionalProperties=False, required=['summary','reusable'],
                   properties=dict(summary=field, reusable=dict(type='array',maxItems=6,items=row),
                       walkthrough=dict(type='object',additionalProperties=False,
                           required=['problem','obstacles_and_attempts','resolution','remaining_limits','evidence'],
                           properties=dict(problem=field,obstacles_and_attempts=dict(type='array',maxItems=12,items=field),
                               resolution=field,remaining_limits=field,evidence=dict(type='array',maxItems=20,items=field))),
                       **experience_fields,
                       **({'method_feedback':dict(type='array',maxItems=8,items=dict(type='object',
                            required=['method','effect','evidence'],additionalProperties=False,properties=dict(
                                method=dict(type='string',maxLength=160),effect=dict(enum=['useful','misleading','wrong','not_applicable']),
                                evidence=dict(type='string',maxLength=740))))} if method_feedback else {}))), dict(type='object'))

    if not owner_confirm:return original
    from . import library_closeout,library_policy
    return Tool(original.name,
        library_policy.CONFIRM+library_policy.USAGE+' '+library_policy.brief(task_origin or {}),
        save,library_closeout.fields(original.arguments),original.returns)

def _publish(root, bench, row, *, kinematic_delivery=None, prelude_delivery=None, _staging=False):
    if not all(row[key].strip() for key in ('applicability','method','recheck')):
        raise ToolFeedbackError('Explain the applicability, procedure and cross-case validation.')
    native_root = bench.root.parent.parents[1]
    accepted = native_root/'operation_cycle/CYCLE_STATE.json'
    files={}
    native_witness=None
    if 'evidence' in row:
        ref=row['evidence'];session=bench.root.parent
        trace=session/f"round_{ref['round_index']:03d}"/'program/TOOL_TRACE.json'
        raw=json.loads(trace.read_bytes());call=raw[ref['tool_index']]
        if call['name']!=ref['tool_name'] or not call.get('feedback',{}).get('ok'):
            raise ToolFeedbackError('Choose a successful, retained tool call from this original stage.')
        native_witness=dict(trace=dict(path=str(trace),sha256=file_hash(trace)),**ref)
        scripts={};job=dict(code={},tool_evidence=native_witness)
        request=dict(timeout_s=0,argv=[],declared_outputs=[])
    elif 'probe' in row:
        from .operation_control_probe_view import sealed_probe
        ref=row['probe']
        preflight_path=native_root/'operation_cycle/preflight'/ref['preflight_id']/'PREFLIGHT.json'
        pf=json.loads(preflight_path.read_bytes())
        result,seal=sealed_probe(pf,ref['phase_id'],ref['probe_id'])
        if pf['id']!=ref['preflight_id'] or result['target']!=ref['object_id']:
            raise ValueError('Choose a measured probe for that object in this case.')
        scripts={}; job=dict(code={},probe=dict(ref,result_sha256=seal['sha256']))
        request=dict(timeout_s=0,argv=[],declared_outputs=[])
        files['SOURCE_PROBE_COMPLETION.json']=Path(seal['path']).with_name('completed.json')
    else:
        request,scripts,job=bench.reviewed_command(row['job'])
        source=bench.job(row['job'])
        files=dict(SOURCE_REQUEST=source/'REQUEST.json', SOURCE_RESULT=source/'RESULT.json')
        if file_hash(files['SOURCE_REQUEST'])!=job['request_sha256'] or file_hash(files['SOURCE_RESULT'])!=job['result_sha256']:
            raise ValueError('The original workbench receipt changed while preserving the method.')
        if request.get('optional_kinematic_reference'):
            from .case_workbench import emitted_reference
            request=emitted_reference(request,json.loads(files['SOURCE_RESULT'].read_bytes()))
        files={key+'.json':value for key,value in files.items()}
    if kinematic_delivery is not None:
        if 'probe' in row:
            raise ToolFeedbackError('Kinematic methods use a verified workbench job.')
        chosen = Path(kinematic_delivery)
        delivery = json.loads(chosen.read_bytes())
        owner=bench.root.parent
        identity=delivery.get('owner_session',{})
        session=Path(identity.get('path','')).resolve()
        if session.parent!=owner.resolve() or session.name not in ('SESSION.json','OWNER_SELECTION.json'):
            raise ToolFeedbackError('Kinematic provenance must bind the original owner selection receipt.')
        selection = json.loads(session.read_bytes())
        if (selection.get('status') != 'stage_complete' or
                selection.get('value',{}).get('state') != 'ready' or
                identity != dict(path=str(session),sha256=file_hash(session))):
            raise ToolFeedbackError('The published kinematic method requires the original accepted owner selection.')
        origin = dict(stage='reference.kinematics',
                      case_input_sha256=file_hash(chosen), selected_state_sha256=file_hash(session), **job)
        files['SOURCE_KINEMATIC_DELIVERY.json']=chosen
    elif prelude_delivery is not None:
        chosen=Path(prelude_delivery)
        delivery=json.loads(chosen.read_bytes())
        review=Path(delivery['scene_review'])
        verdict=json.loads(review.read_bytes())
        if verdict.get('passed') is not True or not verdict.get('owner_signoff'):
            raise ToolFeedbackError('Use the original Prelude owner-signed scene review.')
        origin=dict(stage='reference.scene_completion',case_input_sha256=file_hash(chosen),
                    selected_state_sha256=file_hash(review),**job)
        files['SOURCE_PRELUDE_REVIEW.json']=review
        files['SOURCE_PRELUDE_HANDOFF.json']=chosen
    else:
        origin = dict(case_input_sha256=file_hash(native_root/'NATIVE_DYNAMICS_INPUT.json'),
                      selected_state_sha256=file_hash(accepted), **job)
    readme = ('---\nname: '+row['name']+'\ndescription: '+json.dumps(row['applicability'], ensure_ascii=False)
              +'\n---\n\n'+row['method']+'\n\n## Recheck\n\n'+row['recheck']
              +(('\n\nUse the current case mounts. Confirm results against the active candidate and source evidence.\n') if (kinematic_delivery is not None or prelude_delivery is not None) else '\n\nUse the current case mounts. Confirm results against the active replay and source evidence.\n'))
    value = dict(schema='dex-workbench-skill-v1', name=row['name'], applicability=row['applicability'],
                 recheck=row['recheck'], code=job['code'], source_job=origin, timeout_s=request['timeout_s'],
                 example_argv=request['argv'], declared_outputs=request.get('declared_outputs', []),
                 skill_sha256=hashlib.sha256(readme.encode()).hexdigest())
    if row.get('transfer'):
        value['transfer'] = row['transfer']
        # Bind the short metadata and matching long guidance to the same sealed
        # evidence provenance; no source-specific target answer in the card.
        t=row['transfer']
        card=('\n## Transfer to a new case\n\n'
              +'Mechanism: '+t['mechanism']+'\n\nCurrent inputs: '+', '.join(t['current_inputs'])
              +'\n\nAdaptation: '+t['adaptation']+'\n\nValidation: '+t['validation']
              +'\n\nCounterexample and discriminator: '+t['counterexample']
              +('\n\nExisting methods/tools: '+', '.join(t.get('dependencies',[])) if t.get('dependencies') else '')+'\n')
        readme+=card
        value['skill_sha256']=hashlib.sha256(readme.encode()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]
    value['id'] = row['name']+'-'+fingerprint
    root.mkdir(parents=True, exist_ok=True)
    destination = root/value['id']
    with TemporaryDirectory(dir=root,prefix='.publish-') as pending:
        staged = Path(pending)/value['id']
        staged.mkdir()
        atomic_text(staged/'SKILL.md', readme)
        for name, original in scripts.items():
            target = relative_path(staged/'scripts',name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original,target)
        for name, original in files.items():
            target=staged/name
            identity=file_hash(original)
            shutil.copyfile(original,target)
            if file_hash(target)!=identity:
                raise ToolFeedbackError('Source evidence changed while preserving the method.')
        _promotion_files(staged,value)
        dump(staged/'PROVENANCE.json', value)
        if not destination.exists():
            if _staging:(staged/'.pending').mkdir()
            import os as publication_os
            from .library_closeout import sync_directory
            for folder,_,files in publication_os.walk(staged,topdown=False):
                for name in files:
                    with (Path(folder)/name).open('rb') as durable:publication_os.fsync(durable.fileno())
                sync_directory(folder)
            try:
                staged.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
            sync_directory(destination.parent)
    if json.loads((destination/'PROVENANCE.json').read_bytes()) != value:
        raise ToolFeedbackError('An existing reusable Skill has different provenance.')
    _promotion_files(destination,value)
    return dict(name='workbench:'+value['id'], skill_sha256=value['skill_sha256'], code=value['code'])


def publish_kinematic_methods(owner, delivery, destination=None):
    """Publish only explicitly selected, tested methods. No second model request."""
    from .case_workbench import CaseWorkbench
    owner=Path(owner)
    saved=owner/'CASE_SKILLS.json'
    if not saved.is_file():
        return []
    # New owners have already bound, deduplicated and verified these declarations
    # inside the stage transaction. Keep the old publisher for historical owners.
    if destination is None:
        from .library_closeout import RECEIPT
        receipt=owner/RECEIPT
        if receipt.is_file():
            prior=json.loads(receipt.read_bytes())
            if (prior.get('status')=='recorded' and prior.get('owner_session')==str(owner.resolve())
                    and 'selected_kinematic_skills'in prior):
                refs={r['name']:r for r in prior['skills']}
                return [refs[name]for name in prior['selected_kinematic_skills']]
    root=destination if destination is not None else project_skill_root()
    if root is None:
        return []
    receipt=owner/'KINEMATIC_SKILL_PUBLICATION.json'
    if receipt.is_file() and destination is None:
        published=json.loads(receipt.read_bytes())
        if published and all('error' not in r for r in published):
            return published
    bench=CaseWorkbench(owner,dict,dict,dict)
    records=json.loads(saved.read_bytes())
    published=[]
    for name, versions in records.items():
        if not versions or not versions[-1].get('publish_after_acceptance'):
            continue
        method=versions[-1]
        try:
            if bench.reviewed_command(method['command']['job'])[2] != method['command']:
                raise ToolFeedbackError('Saved kinematic job changed.')
            row=dict(name=name, applicability=method['applicability'], method=method['method'],
                     recheck=method['recheck'], job=method['command']['job'])
            published.append(_publish(root, bench, row, kinematic_delivery=delivery))
        except (OSError, ValueError, KeyError, TypeError) as error:
            published.append(dict(name=name, error=f'{type(error).__name__}: {error}'))
    if published:
        dump(owner/'KINEMATIC_SKILL_PUBLICATION.json',published)
    return published
