"""Host-owned baseline + five revisions, then sealed selection and unseen use.

Only development evidence is available to the program author. Validation is a
single terminal comparison, never a tool for trying another candidate.
"""
from pathlib import Path
import json
import time

from agent_retarget.rgbd.visual_evidence import digest, write
from .experience import load, materialize, fingerprint, validate_entry
from .program import Tool, ToolFeedbackError
from .observe import obj


def _continuation_identity(receipt_path, plan_path, output, plan, frozen, schema):
    """Shared immutable inputs, environment and departed-host admission."""
    import os
    receipt_path=Path(receipt_path).resolve()
    value=json.loads(receipt_path.read_text())
    if (value.get('schema')!=schema
            or Path(value['output']).resolve()!=output
            or value['plan_sha256']!=digest(plan_path)
            or plan.get('mode') not in ('solver_improvement','pipeline_improvement')):
        raise ValueError('Continuation must bind this exact solver campaign and plan')
    for name,signature in value['input_sha256'].items():
        if digest(name)!=signature:raise ValueError('Continuation input evidence changed')
    for key,expected in value['environment'].items():
        if os.environ.get(key)!=expected:raise ValueError('Frozen execution environment changed: '+key)
    old=value['previous_host'];proc=Path('/proc')/str(old['pid'])
    try:
        stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
    except (FileNotFoundError,ProcessLookupError):
        pass
    else:
        if stat[0]!='Z' and stat[19]==str(old['start_ticks']):
            raise ValueError('Previous RSI host is still alive; no concurrent continuation')
    inputs=output/'INPUTS.json'
    previous=json.loads(inputs.read_text())
    if (previous['plan']!=plan or previous['input_sha256']!=frozen
            or value['input_sha256'].get(str(inputs))!=digest(inputs)):
        raise ValueError('Original campaign plan/dependencies differ from continuation')
    start=value['original_started_unix_s']
    if type(start) not in (int,float) or not 0<start<=time.time():
        raise ValueError('Original host start is required for cumulative wall cost')
    return value


def baseline_continuation(receipt_path, plan_path, output, plan, frozen):
    """Attach only r0 after its former host exits; no RSI answer is replayed."""
    value=_continuation_identity(receipt_path,plan_path,output,plan,frozen,
        'dex-rsi-baseline-host-continuation-v1')
    for name in ('rounds','candidates','merged_candidate','release','independent_test'):
        folder=output/name
        if folder.exists() and any(folder.iterdir()):
            raise ValueError('An RSI modification/test already started; baseline-only continuation cannot replay it')
    if (output/'RSI.json').exists():raise ValueError('Completed campaigns are not baseline continuations')
    write(output/'HOST_CONTINUATION.json',dict(value,receipt_sha256=digest(receipt_path),
        current_host_source_sha256=digest(__file__),continued_unix_s=time.time(),
        physics_restarted=False,model_answers_replayed=False,
        changes=['Preserve declared stage scope: retarget only for solver, reference and retarget for pipeline',
                 'Require real reference/initialization intervention for promotion',
                 'Reject unchanged library releases'],
        scientific_task_inputs_changed=False))
    return float(value['original_started_unix_s'])


def submitted_candidate_continuation(receipt_path, plan_path, output, plan, frozen, *, validate_only=False):
    """Admit a committed proposal after interface failure, without inventing ready.

    This does not rerun the timed-out program or grant it extra tool/model time.
    The unchanged submitted library must still run the entire development set.
    """
    admission_started=time.time()
    value=_continuation_identity(receipt_path,plan_path,output,plan,frozen,
        'dex-rsi-submitted-candidate-continuation-v1')
    def bound(path):
        path=Path(path).resolve()
        if value['input_sha256'].get(str(path))!=digest(path):
            raise ValueError('Submitted candidate evidence was not explicitly bound')
        return json.loads(path.read_text())
    round_number=value.get('development_round',1)
    if type(round_number) is not int or not 1<=round_number<=5:
        raise ValueError('Continuation development round is outside the original five-round plan')
    prior=bound(value['prior_cycle_result'])
    if (prior!=json.loads((output/'RSI.json').read_text())
            or prior.get('status')!='incomplete_development'
            or prior.get('completed_development_rounds')!=round_number-1
            or prior.get('development_failure')!=dict(round=round_number,reason='modification_session_did_not_deliver_candidate')
            or prior.get('independent_test_attempted') is not False):
        raise ValueError('Only the current submitted, unevaluated revision may continue')
    completed=[];parent_path=Path(plan['base_release']).resolve()
    previous_iterations=None
    if round_number>1:
        previous_iterations=bound(value['prior_iterations'])
        if (Path(value['prior_iterations']).resolve()==output/'ITERATIONS.json'
                or previous_iterations!=json.loads((output/'ITERATIONS.json').read_text())
                or previous_iterations.get('completed_development_rounds')!=round_number-1
                or [r.get('iteration') for r in previous_iterations.get('iterations',[])]!=list(range(round_number))
                or len(value.get('completed_candidates',[]))!=round_number-1
                or len(prior.get('modification_sessions',[]))!=round_number):
            raise ValueError('Previously completed development rounds changed')
        for number,record in enumerate(value['completed_candidates'],1):
            item=previous_iterations['iterations'][number]
            path=Path(record['experience']).resolve();bound(path)
            candidate_library=load(path,allow_candidate=True)
            comparison=bound(record['comparison'])
            if (record.get('round')!=number or item.get('handle')!=f'candidate_{number:03d}'
                    or item.get('content_sha256')!=candidate_library['content_sha256']
                    or item.get('parent_content_sha256')!=load(parent_path,allow_candidate=True)['content_sha256']
                    or comparison!=dict(parent=item['comparison_to_parent'],baseline=item['comparison_to_baseline'])
                    or item.get('adopted_as_next_parent')!=bool(comparison['parent']['accepted'] and comparison['baseline']['non_regression'])):
                raise ValueError('Prior candidate parent, comparison or selection changed')
            batch_input=bound(Path(record['batch'])/'BATCH_INPUT.json')
            if (batch_input.get('tasks')!=plan['development'] or batch_input.get('experience_sha256')!=digest(path)
                    or batch_input.get('development') is not True):
                raise ValueError('Completed candidate batch identity changed')
            completed.append(dict(record,iteration=item))
            if item['adopted_as_next_parent']:parent_path=path
    session_path=output/f'rounds/round_{round_number:02d}/session/SESSION.json';session=bound(session_path)
    rounds=session.get('rounds') or []
    if (session.get('status')!='budget_exhausted' or session.get('model_calls')!=plan['max_rounds']
            or len(rounds)!=plan['max_rounds'] or any(r.get('accepted_by_host') for r in rounds)):
        raise ValueError('Original exhausted session and every model answer must be retained')
    for index,round_ in enumerate(rounds):
        folder=session_path.parent/f'round_{index:03d}'/'program'
        execution=bound(folder/'RESULT.json')
        if (execution!=round_.get('execution')
                or value['input_sha256'].get(str(folder/'program.py'))!=execution['program_sha256']
                or digest(folder/'program.py')!=execution['program_sha256']):
            raise ValueError('Original program/session identity changed')
    last=rounds[-1]['execution'];calls=last.get('tool_calls') or []
    policy=bound(session_path.parent/f'round_{len(rounds)-1:03d}/program/EXECUTION_POLICY.json')
    trace=bound(session_path.parent/f'round_{len(rounds)-1:03d}/program/TOOL_TRACE.json')
    submissions=[c for r in rounds for c in r['execution'].get('tool_calls',[]) if c['name']=='propose_revision']
    timed_out=(last.get('ok') is False and last.get('value') is None
        and last.get('error')=='TimeoutError: Generated program exceeded host wall-clock limit'
        and last.get('returncode')==-9 and last.get('wall_s',0)>policy['limits']['wall_s'])
    submitted_working=(last.get('ok') is True and last.get('returncode')==0 and last.get('error') is None
        and isinstance(last.get('value'),dict) and last['value'].get('state')=='working'
        and last['value'].get('candidate') is None and bool(last['value'].get('explanation'))
        and last.get('wall_s',0)<=policy['limits']['wall_s'])
    if (not (timed_out or submitted_working)
            or last.get('artifact_integrity',{}).get('verified') is not True
            or policy['limits']['wall_s']!=plan['program_wall_s']
            or len(submissions)!=1 or not calls or calls[-1]!=submissions[0] or trace!=calls
            or any(c.get('feedback',{}).get('ok') is not True for c in calls)):
        raise ValueError('Only a committed final proposal with retained timeout or working output can continue')
    call=submissions[0];submitted=call['feedback']['value'];kwargs=call.get('kwargs') or {}
    if len(kwargs.get('entries') or []) != len({(e.get('role'),e.get('name')) for e in kwargs.get('entries',[])}):
        raise ValueError('Ambiguous duplicate proposal entries')
    handle=f'candidate_{round_number:03d}'
    candidate=output/'candidates'/handle/'EXPERIENCE.json'
    bound(candidate);programs=load(candidate,allow_candidate=True)
    parent=load(parent_path,allow_candidate=True);rationale=bound(candidate.parent/'RATIONALE.json')
    entries=kwargs.get('entries') or [];merged={(e['role'],e['name']):e for e in parent['entries']}
    for entry in entries:
        validate_entry(entry)
        roles=('reference','retarget') if plan.get('mode')=='pipeline_improvement' else ('retarget',)
        if entry['role'] not in roles:raise ValueError('Candidate changed a stage outside this fixed campaign')
        merged[(entry['role'],entry['name'])]=entry
    expected=[merged[k] for k in sorted(merged)]
    if (call.get('args') or not entries or programs['status']!='candidate'
            or programs['entries']!=expected or programs['parent_sha256']!=digest(parent_path)
            or programs['content_sha256']==parent['content_sha256']
            or submitted!=dict(handle=handle,content_sha256=fingerprint(expected),released=False)
            or rationale!=dict(explanation=kwargs.get('explanation'),development_round=round_number,
                parent_sha256=digest(parent_path),parent_content_sha256=parent['content_sha256'])):
        raise ValueError('Committed candidate differs from the actual successful submission')
    for name,allowed in (('rounds',{f'round_{n:02d}' for n in range(1,round_number+1)}),
                         ('candidates',{f'candidate_{n:03d}' for n in range(1,round_number+1)}),
                         ('development',{f'candidate_{n:03d}' for n in range(1,round_number)}),('merged_candidate',set()),('release',set()),
                         ('validation',set()),('independent_test',set())):
        folder=output/name
        if folder.exists() and any(p.name not in allowed for p in folder.iterdir()):
            raise ValueError('Later evaluation or modification already started')
    evidence=dict(value['input_sha256']);evidence[str(Path(receipt_path).resolve())]=digest(receipt_path)
    admitted=dict(value,receipt_sha256=digest(receipt_path),continued_unix_s=time.time(),
        current_host_source_sha256=digest(__file__),original_session_status=session['status'],
        original_program_status='host_wall_timeout' if timed_out else 'submitted_but_model_returned_working',
        original_program_wall_s=last['wall_s'],
        original_program_limit_s=policy['limits']['wall_s'],
        original_tool_wall_s=sum(c['wall_s'] for c in calls),model_ready_observed=False,
        actual_submission_verified=True,extra_model_calls_for_this_revision=0,
        original_budget_claimed_satisfied=not timed_out,physics_restarted=False,model_answers_replayed=False,
        candidate_is_not_promoted=True,full_development_evaluation_required=True)
    continuation_started=time.time()
    admitted['admission_validation_wall_s']=continuation_started-admission_started
    admitted['original_tool_absolute_timestamps']='unavailable; original trace records durations only'
    receipt=output/('HOST_SUBMISSION_CONTINUATION.json' if round_number==1 else f'HOST_SUBMISSION_CONTINUATION_{round_number:02d}.json')
    if receipt.exists():raise ValueError('This submitted-round continuation was already admitted')
    if validate_only:
        return dict(validated=True,submitted_round=round_number,candidate=str(candidate),
            content_sha256=programs['content_sha256'],completed_rounds_retained=len(completed),
            model_ready_observed=False,original_program_status=admitted['original_program_status'],
            original_program_wall_s=last['wall_s'],additional_model_calls=0,admission_validation_wall_s=admitted['admission_validation_wall_s'])
    write(receipt,admitted)
    evidence[str(receipt)]=digest(receipt)
    result=dict(started_unix_s=float(value['original_started_unix_s']),session=session,
        path=candidate,content_sha256=programs['content_sha256'],input_sha256=evidence,receipt=admitted,
        active_receipt_path=receipt,submitted_round=round_number,completed_candidates=completed,
        previous_iterations=previous_iterations,previous_sessions=prior.get('modification_sessions',[])[:round_number-1])
    if value.get('origin_campaign'):result['origin_output']=Path(value['origin_campaign']).resolve()
    return result


def completed_candidate_continuation(receipt_path, plan_path, output, plan, frozen, *, validate_only=False):
    """Finish a terminal G1 batch after host archival failure; never replay G1.

    The former submitted-program timeout remains a failed session. All task
    exits, including infrastructure failures, are consumed unchanged by the
    existing batch reader and comparison. Missing tasks are not dispatchable.
    """
    request=json.loads(Path(receipt_path).read_text())
    destination=output
    origin=Path(request.get('origin_campaign',output)).resolve()
    if origin!=destination and Path(request.get('destination_campaign','')).resolve()!=destination:
        raise ValueError('Continuation destination differs from its explicit request')
    value=_continuation_identity(receipt_path,plan_path,origin,plan,frozen,
        'dex-rsi-completed-candidate-continuation-v1')
    output=origin
    def bound(path):
        path=Path(path).resolve()
        if value['input_sha256'].get(str(path))!=digest(path):
            raise ValueError('Completed candidate continuation lacks bound original evidence')
        return json.loads(path.read_text())
    previous_path=output/'HOST_SUBMISSION_CONTINUATION.json';previous=bound(previous_path)
    request_path=Path(value['previous_submission_request']);request=bound(request_path)
    if (request.get('schema')!='dex-rsi-submitted-candidate-continuation-v1'
            or previous.get('receipt_sha256')!=digest(request_path)
            or any(previous.get(k)!=v for k,v in request.items() if k!='original_tool_absolute_timestamps')
            or previous.get('actual_submission_verified') is not True
            or previous.get('model_ready_observed') is not False
            or previous.get('extra_model_calls_for_this_revision')!=0):
        raise ValueError('The original submitted-candidate admission chain changed')
    for name,signature in request['input_sha256'].items():
        if digest(name)!=signature:raise ValueError('Original submitted program evidence changed')
    prior=bound(value['prior_host_status']);current=json.loads((output/'RSI.json').read_text())
    if (current!=prior or prior.get('status')!='submitted_candidate_validation_running'
            or prior.get('completed_development_rounds')!=0
            or prior.get('model_ready_observed') is not False
            or prior.get('additional_model_calls_for_revision')!=0
            or Path(prior['infrastructure_continuation']).resolve()!=previous_path):
        raise ValueError('Only an interrupted, not yet compared G1 validation may continue')
    iterations=bound(value['prior_iterations'])
    if iterations!=json.loads((output/'ITERATIONS.json').read_text()):
        raise ValueError('Original G0 iteration snapshot changed before continuation')
    if iterations.get('completed_development_rounds')!=0 or len(iterations.get('iterations',[]))!=1:
        raise ValueError('A development comparison already changed the parent')
    for name,allowed in (('rounds',{'round_01'}),('candidates',{'candidate_001'}),
                         ('development',{'candidate_001'}),('merged_candidate',set()),
                         ('release',set()),('validation',set()),('independent_test',set())):
        folder=output/name
        if folder.exists() and any(p.name not in allowed for p in folder.iterdir()):
            raise ValueError('Later revision, selection or test already started')
    candidate=output/'candidates/candidate_001/EXPERIENCE.json';bound(candidate)
    library=load(candidate,allow_candidate=True)
    session=bound(output/'rounds/round_01/session/SESSION.json')
    submissions=[c for r in session.get('rounds',[]) for c in r['execution'].get('tool_calls',[])
                 if c.get('name')=='propose_revision']
    if (session.get('status')!='budget_exhausted' or session.get('model_calls')!=plan['max_rounds']
            or len(submissions)!=1 or submissions[0].get('feedback',{}).get('ok') is not True
            or submissions[0]['feedback']['value']!=dict(handle='candidate_001',
                content_sha256=library['content_sha256'],released=False)):
        raise ValueError('The retained G1 session no longer identifies the submitted candidate')
    folder=output/'development/candidate_001';batch_input=bound(folder/'BATCH_INPUT.json')
    expected_inputs={str(Path(t['task_plan']).resolve()):digest(t['task_plan']) for t in plan['development']}
    expected_inputs[str(candidate)]=digest(candidate)
    if batch_input!=dict(tasks=plan['development'],experience_sha256=digest(candidate),
            input_sha256=expected_inputs,development=True,host_resources=plan.get('resources')):
        raise ValueError('Completed development batch inputs, library or resources changed')
    from .batch import _task_paths,_check_receipt,_terminal_exit,_process_identity,_same_process
    tasks=plan['development'];records=[]
    for index,task in enumerate(tasks):
        item,command,actual=_task_paths(folder,index,task,True,plan.get('resources'))
        row=bound(item/'RESULT.json');bound(item/'TASK_PROCESS.json');bound(item/'TASK_EXIT.json')
        if plan.get('resources') is not None:bound(item/'GPU_LEASE.json')
        task_plan=json.loads(Path(task['task_plan']).read_text());task_plan['experience']=str(candidate)
        record=_check_receipt(item,task,candidate,task_plan,command,actual,plan.get('resources'))
        if _same_process(record,_process_identity(record['pid'])):
            raise ValueError('Completed candidate still has an active task')
        returncode,_=_terminal_exit(item,record)
        if (row.get('returncode')!=returncode or row.get('source_id')!=task['source_id']
                or row.get('name')!=task['name'] or row.get('task_result')!=str(item/'RESULT.json')
                or row.get('task_output')!=str(item/'run') or not row.get('input_sha256')):
            raise ValueError('Completed candidate result does not bind its real process exit')
        # Existing run_batch(resume=True) performs full archived-input checking.
        # This admission additionally binds every original row before it can run.
        records.append(dict(name=task['name'],source_id=task['source_id'],returncode=returncode,
                            result_sha256=digest(item/'RESULT.json')))
    receipt=destination/'HOST_EVALUATION_CONTINUATION.json'
    admitted=dict(value,receipt_sha256=digest(receipt_path),continued_unix_s=time.time(),
        current_host_source_sha256=digest(__file__),original_session_status='budget_exhausted',
        model_ready_observed=False,extra_model_calls_for_this_revision=0,
        original_budget_claimed_satisfied=False,original_task_results_preserved=True,
        original_exit_preserved=True,new_g1_tasks_allowed=False,terminal_tasks=records,
        origin_campaign=str(origin),destination_campaign=str(destination),historical_campaign_read_only=True,
        prior_cycle_result=previous['prior_cycle_result'])
    if receipt.exists():raise ValueError('This completed-batch continuation was already admitted')
    if validate_only:
        return dict(validated=True,terminal_tasks=records,origin_campaign=str(origin),destination_campaign=str(destination),
            new_g1_tasks_allowed=False,model_ready_observed=False,original_results_preserved=True)
    if origin!=destination:
        inputs=destination/'INPUTS.json'
        if inputs.exists():raise ValueError('Continuation destination already has scientific inputs')
        write(inputs,json.loads((origin/'INPUTS.json').read_text()))
    write(receipt,admitted)
    evidence={**value['input_sha256'],str(Path(receipt_path).resolve()):digest(receipt_path),
              str(receipt):digest(receipt)}
    return dict(started_unix_s=float(value['original_started_unix_s']),session=session,
        path=candidate,content_sha256=library['content_sha256'],input_sha256=evidence,
        receipt=admitted,active_receipt_path=receipt,reuse_completed_batch=True,origin_output=origin)


def read_terminal_batch(tasks,experience,folder,*,development,resources=None):
    """Existing batch admission/exit/result checks, without writing old outputs."""
    from .batch import (_task_paths,_check_receipt,_terminal_exit,_process_identity,
        _same_process,_saved_result,validate_resources)
    resources=validate_resources(resources) if resources is not None else None
    folder=Path(folder).resolve();experience=Path(experience).resolve()
    expected=dict(tasks=tasks,experience_sha256=digest(experience),development=development,
        host_resources=resources,input_sha256={**{str(Path(t['task_plan']).resolve()):digest(t['task_plan'])
            for t in tasks},str(experience):digest(experience)})
    if json.loads((folder/'BATCH_INPUT.json').read_text())!=expected:
        raise ValueError('Read-only batch differs from its frozen task/library inputs')
    rows=[]
    for i,task in enumerate(tasks):
        item,command,actual=_task_paths(folder,i,task,development,resources)
        plan=json.loads(Path(task['task_plan']).read_text());plan['experience']=str(experience)
        record=_check_receipt(item,task,experience,plan,command,actual,resources)
        if _same_process(record,_process_identity(record['pid'])):
            raise ValueError('Historical task remains active; read-only continuation refuses attachment')
        _terminal_exit(item,record)
        rows.append(_saved_result(item,task,tasks,i,development,record))
    return rows


def freeze_batch_evidence(rows, folder):
    """Reuse the batch writer's authoritative content manifest, not a rescan.

    run_batch has already verified these bytes during archival or resume. The
    next campaign boundary rechecks them. A missing required receipt is not
    skipped or turned into a successful task; ambiguous unindexed files do not
    become scientific evidence simply because their name is RESULT.json.
    """
    frozen={}
    for row in rows:
        result=row.get('task_result')
        if result is None:
            continue  # in-memory host fixtures have no persisted task identity
        path=Path(result).resolve()
        if not path.is_relative_to(Path(folder).resolve()):
            raise ValueError('Batch result escaped the declared batch')
        raw=json.loads(path.read_text())
        if {k:v for k,v in raw.items() if k!='input_sha256'}!=row:
            raise ValueError('Batch row differs from its authoritative task receipt')
        evidence=raw.get('input_sha256')
        if not isinstance(evidence,dict):raise ValueError('Batch receipt lacks its content manifest')
        for name,signature in evidence.items():
            if name in frozen and frozen[name]!=signature:
                raise ValueError('Batch evidence contains conflicting content identities')
            frozen[name]=signature
        frozen[str(path)]=digest(path)
    return frozen


def development_queues(rows):
    """Task outcomes, not absence of a Python exception, determine the queues."""
    from .rsi import selected_row
    queues = dict(failure=[], success=[])
    for index, original in enumerate(rows):
        row = selected_row(original)
        score = row.get('score') or {}
        metrics = row.get('metrics') or {}
        complete = (row.get('algorithm_returncode', row.get('returncode')) == 0 and score.get('complete') is True
                    and score.get('artifacts_complete') is not False)
        validity = (metrics.get('reference_reconstruction_valid') is True if row.get('task_kind')=='reference_improvement'
                    else metrics.get('physical_valid') is True)
        success = complete and score.get('source_consistent') is True and validity
        queues['success' if success else 'failure'].append(dict(
            task_index=index, source_id=row['source_id'], name=row['name'],
            reason='complete_source_consistent_execution' if success else
                ('execution_or_delivery_incomplete' if not complete else 'task_fidelity_or_physical_validity_unconfirmed')))
    return queues


class DevelopmentSnapshot:
    """Public JSON projections captured between full content checks, never stat-cached.

    Programs read immutable host memory. Original files are checked again before
    any submitted candidate can cause numerical work. No private fields acquire
    visibility: the existing development_traces/public_feedback projection owns it.
    """
    def __init__(self, groups, roles, check):
        from . import rsi
        from .history import reader
        check()
        self.records=[];self.lookup={};unique={}
        for group,rows in groups.items():
            for index,row in enumerate(rows):
                for role in roles:
                    key=(row.get('task_output'),fingerprint(row),role)
                    if key not in unique:
                        traces=rsi.development_traces(row.get('task_output',''),role) if row.get('task_output') else []
                        record=dict(feedback=rsi.public_feedback([row])[0],
                            object_loss=rsi.object_loss_rows([row])[0],traces=traces)
                        unique[key]=len(self.records);self.records.append(record)
                    self.lookup[(group,index,role)]=unique[key]
        check()
        self._reader=reader(self.records).function
        self.identities=[fingerprint(record) for record in self.records]

    def inspect(self, task_index, role, baseline=False, parent=False):
        group='baseline' if baseline else 'parent' if parent else 'last'
        try:index=self.lookup[(group,task_index,role)]
        except KeyError:raise ToolFeedbackError('Unknown development task or role') from None
        record=self.records[index];feedback=record['feedback'];score=feedback['score']
        summaries=[]
        for n,trace in enumerate(record['traces']):
            api=trace.get('program_api') or {}
            summaries.append(dict(revision=trace.get('revision'),stage=trace.get('stage'),status=trace.get('status'),
                program_count=len(trace.get('rounds',[])),tool_names=[t['name'] for t in api.get('tools',[])],
                api_ref=dict(record_index=index,path=f'/traces/{n}/program_api'),
                programs_ref=dict(record_index=index,path=f'/traces/{n}/rounds')))
        return dict(record_index=index,content_sha256=self.identities[index],
            feedback={k:feedback.get(k) for k in ('name','source_id','status','score','original_returncode',
                'algorithm_returncode','postprocessing_fault_repaired','reconciled_delivery')},
            object_loss=record['object_loss'],stages=summaries,
            details_ref=dict(record_index=index,path=''),
            note='Use read_development for exact API/context/programs. This is a public immutable snapshot; no new provider call.')

    def read(self, record_index, path='', offset=0, limit=8):
        page=self._reader(record_index,path,offset,limit)
        def rename(value):
            if isinstance(value,dict):
                return {('evidence_ref' if k=='history_ref' else k):
                    (dict(record_index=v['round_index'],path=v['path'],sha256=v['sha256']) if k=='history_ref' else rename(v))
                    for k,v in value.items()}
            if isinstance(value,list):return [rename(v) for v in value]
            return value
        return rename(page)

    def analyze_batch(self, group='last'):
        from .rsi_batch_analysis import summarize
        if group not in ('last','parent','baseline'):
            raise ToolFeedbackError('Only completed development snapshots are available')
        return summarize(self.records,self.lookup,group=group)


def improve_solver(plan_path, output, plan, *, resume_baseline=None, resume_submitted_candidate=None, development_experience=None, baseline_retries=None):
    # Reuse the exact batch runner, public evidence projection and comparator.
    # Import the module so legacy tests/host integrations can inject the same hooks.
    from . import rsi
    output = Path(output).resolve()
    if resume_baseline is not None and resume_submitted_candidate is not None:
        raise ValueError('Choose one explicit host continuation')
    continuing = resume_baseline is not None or resume_submitted_candidate is not None
    if not continuing:output.mkdir(parents=True, exist_ok=False)
    started_unix_s = time.time()
    segment_started_unix_s = started_unix_s
    mode = plan.get('mode', 'solver_improvement')
    reference_development = mode == 'reference_improvement'
    if development_experience is not None and reference_development:
        raise ValueError('Dynamics teachers cannot be silently used for reference development')
    if baseline_retries is not None and (reference_development or not continuing):
        raise ValueError('Explicit interface retries attach to an existing solver baseline')
    frozen = {str(Path(plan_path).resolve()): digest(plan_path),
              str(Path(plan['base_release']).resolve()): digest(plan['base_release'])}
    frozen.update(rsi.source_manifest_inputs(plan))
    for split in ('development', 'validation', 'test'):
        for task in plan[split]:
            task_path = Path(task['task_plan']).resolve()
            reference = Path(json.loads(task_path.read_text())['reference_plan']).resolve()
            manifest = Path(json.loads(reference.read_text())['manifest']).resolve()
            for path in (task_path, reference, manifest):
                frozen[str(path)] = digest(path)
    submitted_continuation = None
    if resume_submitted_candidate is not None:
        admit=(completed_candidate_continuation if json.loads(Path(resume_submitted_candidate).read_text()).get('schema')
            == 'dex-rsi-completed-candidate-continuation-v1' else submitted_candidate_continuation)
        submitted_continuation=admit(resume_submitted_candidate,plan_path,output,plan,frozen)
        started_unix_s=submitted_continuation['started_unix_s']
        frozen.update(submitted_continuation['input_sha256'])
        # Preserve the failed cycle in the bound prior receipt; current status
        # describes host validation, never a retroactive successful model reply.
        prior=json.loads(Path(submitted_continuation['receipt']['prior_cycle_result']).read_text())
        write(output/'RSI.json',dict(prior,status='submitted_candidate_validation_running',
            infrastructure_continuation=str(submitted_continuation.get('active_receipt_path',output/'HOST_SUBMISSION_CONTINUATION.json')),
            prior_cycle_result=submitted_continuation['receipt']['prior_cycle_result'],
            model_ready_observed=False,additional_model_calls_for_revision=0,
            wall_s=time.time()-started_unix_s))
    elif resume_baseline is not None:
        started_unix_s=baseline_continuation(resume_baseline,plan_path,output,plan,frozen)
    else:
        write(output/'INPUTS.json', dict(input_sha256=frozen, plan=plan))

    # A separately authorized authoring input does not rewrite the frozen task
    # plans or pretend that a historical attempt is an eleventh development task.
    # Baseline continuation above must pass against the ORIGINAL INPUTS.json.
    teacher = None
    teacher_summary = []
    teacher_receipt = output/'AUTHORING_EXPERIENCE.json'
    if development_experience is not None:
        from .rsi_experience import DevelopmentExperience
        teacher = DevelopmentExperience(development_experience, forbidden_source_ids={
            t['source_id'] for split in ('validation', 'test') for t in plan[split]})
        teacher_summary = teacher.summary()
        binding = dict(schema='dex-rsi-authoring-experience-v1',
            manifest=str(teacher.manifest_path), input_sha256=dict(teacher.input_sha256),
            summary=teacher_summary, task_inputs_sha256=digest(output/'INPUTS.json'),
            development_task_count=len(plan['development']),
            development_source_denominator=len({t['source_id'] for t in plan['development']}),
            added_evaluation_sources=0, available_to='rsi_modification_session_only',
            task_answer_access=False, published_skill=False)
        if teacher_receipt.exists():
            if json.loads(teacher_receipt.read_text()) != binding:
                raise ValueError('Previously bound development teacher cannot change during a campaign')
        else:
            write(teacher_receipt, binding)
        frozen.update(teacher.input_sha256)
        frozen[str(teacher_receipt)] = digest(teacher_receipt)
    elif teacher_receipt.exists():
        raise ValueError('Continuation must retain the explicitly bound development experience')

    retries = None
    if baseline_retries is not None:
        from .rsi_baseline_retry import BaselineRetries
        retries = BaselineRetries(baseline_retries, plan)
        frozen.update(retries.input_sha256)
        retry_origin=(submitted_continuation or {}).get('origin_output',output)
        if not retries.retry_output.is_relative_to(retry_origin/'infrastructure_retries'):
            raise ValueError('Authorized retry output must stay in this campaign infrastructure tree')

    def check():
        try:
            if any(digest(p)!=h for p,h in frozen.items()):
                raise RuntimeError('Frozen RSI input, parent program, split or protocol changed')
        except (OSError,RuntimeError) as error:
            write(output/'HOST_EVIDENCE_ERROR.json',dict(error_type=type(error).__name__,
                error=str(error),full_content_check=True,observed_unix_s=time.time(),
                expected_hashes_preserved=True,missing_evidence_ignored=False,
                new_scientific_attempt=False))
            raise

    def batch(tasks, experience, folder, *, development):
        check()
        historical=(submitted_continuation or {}).get('origin_output')
        reuse_historical=historical is not None and folder in ('baseline/development','development/candidate_001')
        evidence_folder=(historical/folder) if reuse_historical else output/folder
        if reuse_historical:
            rows=read_terminal_batch(tasks,experience,evidence_folder,development=development,resources=plan.get('resources'))
            if historical!=output:
                write(output/folder/'BATCH.json',dict(rows=rows,expected=len(tasks),
                    historical_batch=str(evidence_folder),historical_batch_input_sha256=digest(evidence_folder/'BATCH_INPUT.json'),
                    original_results_preserved=True,scientific_tasks_repeated=False,additional_model_calls=0))
        elif reference_development:
            from .reference_development import run_reference_batch
            rows = run_reference_batch(tasks, experience, output/folder, development=development)
        else:
            resource_kwargs = {'resources': plan['resources']} if 'resources' in plan else {}
            if continuing and (folder=='baseline/development' or (submitted_continuation is not None
                    and submitted_continuation.get('reuse_completed_batch') and folder=='development/candidate_001')):
                resource_kwargs['resume']=True
            rows = rsi.run_batch(tasks, experience, output/folder, development=development, **resource_kwargs)
        check()
        if [(r.get('name'), r['source_id']) for r in rows] != [(t['name'], t['source_id']) for t in tasks]:
            raise RuntimeError('Full batch denominator/order changed')
        # All downstream promotion evidence is content-bound, including failures.
        frozen.update(freeze_batch_evidence(rows,evidence_folder))
        # Freeze the evidence for host-only postprocessing repairs alongside
        # the original result. Never rewrite task exit, loss or cost records.
        from .postprocessing_repair import recover_postprocessing,recover_cost_reconstruction
        for row in rows:
            if row.get('task_output') and row.get('task_result'):
                _, repaired_inputs = recover_postprocessing(row)
                frozen.update(repaired_inputs)
                _, cost_inputs = recover_cost_reconstruction(row)
                frozen.update(cost_inputs)
        return rows

    baseline = batch(plan['development'], plan['base_release'], 'baseline/development', development=True)
    if retries is not None:
        # The authorized retry runner may already be using the same run_batch.
        # Wait for its lock; never dispatch a duplicate while it owns the batch.
        # If it exited unexpectedly, the existing resume path checks real child
        # identities and terminal receipts before attaching to them.
        import fcntl
        retry_folder = retries.retry_output
        if not (retry_folder/'BATCH_INPUT.json').is_file():
            raise ValueError('Authorized retry batch must be launched and frozen before RSI attachment')
        check()
        if (submitted_continuation or {}).get('origin_output') is not None:
            retry_rows=read_terminal_batch(retries.tasks,plan['base_release'],retry_folder,
                development=True,resources=plan.get('resources'))
        else:
            with (retry_folder/'batch.lock').open('a') as retry_lock:
                fcntl.flock(retry_lock, fcntl.LOCK_EX)
            resource_kwargs = {'resources': plan['resources']} if 'resources' in plan else {}
            retry_rows = rsi.run_batch(retries.tasks, plan['base_release'], retry_folder,
                development=True, resume=True, **resource_kwargs)
        baseline = retries.apply(baseline, retry_rows)
        frozen.update(retries.input_sha256)
        effective = output/'baseline/EFFECTIVE_BASELINE.json'
        write(effective, dict(schema='dex-rsi-effective-baseline-v1',rows=baseline, expected=len(plan['development']),
            source_denominator=len({t['source_id'] for t in plan['development']}),
            interface_retry_manifest=str(retries.manifest_path),
            interface_retry_manifest_sha256=digest(retries.manifest_path),
            original_batch_preserved=True, quality_based_selection=False,
            input_sha256=dict(retries.input_sha256)))
        frozen[str(effective)] = digest(effective)
    iterations = [dict(iteration=0, kind='baseline', object_loss=rsi.object_loss_rows(baseline),
                       queues=development_queues(baseline))]
    parent_path = Path(plan['base_release']).resolve()
    parent_rows = baseline
    last_rows = baseline
    sessions = []
    completed_rounds = 0
    failure = None
    search_modes = {json.loads(Path(t['task_plan']).read_text()).get('retarget_options', {}).get('search_mode', 'stock')
                    for split in ('development', 'validation', 'test') for t in plan[split]}
    kinds = ['procedure'] if reference_development or search_modes == {'stock'} else ['procedure', 'selector', 'skill']
    roles = (['reference'] if reference_development else
             ['reference','retarget'] if mode=='pipeline_improvement' else ['retarget'])
    entry = obj(dict(name=dict(type='string', minLength=1),
        role=dict(enum=roles), kind=dict(enum=kinds),
        program=dict(type='string', minLength=1, maxLength=64000),
        explanation=dict(type='string', minLength=1), conditions=dict(type='string', minLength=1),
        dependencies=dict(type='array', uniqueItems=True, items=dict(type='string', minLength=1))))
    contract = obj(dict(state=dict(enum=['working', 'ready']), candidate=dict(type=['string','null']),
                        explanation=dict(type='string')))
    write(output/'MODIFICATION_POLICY.json', dict(mode=mode, development_rounds=5,
        baseline_separate=True, read_only=['Original evidence', 'Parent candidate', 'Fixed task plans and metrics'],
        mutable_objects=['Isolated named program revisions in '+', '.join(roles)],
        forbidden=['Validation/test observations', 'Evaluator or GT edits', 'Physics/budget changes', 'Self publication'],
        validation='Host-only single terminal comparison after merged full-development revalidation'))

    def save_iterations():
        write(output/'ITERATIONS.json', dict(mode=mode, iterations=iterations,
            metric_reference=('Private original object GT; full corrected reference, NOT physical execution' if reference_development
                else 'Immutable original object GT; actual complete dynamics execution'),
            required_development_rounds=5, completed_development_rounds=completed_rounds,
            maximum_total_iterations=6, baseline_separate=True, raw_order_retained=True,
            monotonic_improvement_claimed=False, test_feedback_included=False,
            source_denominator=len({t['source_id'] for t in plan['development']})))

    if not (submitted_continuation or {}).get('completed_candidates'):save_iterations()
    for round_number in range(1, 6):
        check()
        handle = f'candidate_{round_number:03d}'
        proposal = {}
        parent = load(parent_path, allow_candidate=True)
        queues = development_queues(last_rows)
        round_folder = output/'rounds'/f'round_{round_number:02d}'
        prior_candidates=(submitted_continuation or {}).get('completed_candidates',[])
        if round_number<=len(prior_candidates):
            record=prior_candidates[round_number-1]
            rows=read_terminal_batch(plan['development'],record['experience'],record['batch'],
                development=True,resources=plan.get('resources'))
            frozen.update(freeze_batch_evidence(rows,record['batch']))
            saved=record['iteration']
            loss=rsi.object_loss_rows(rows)
            numeric=lambda values:[{k:v for k,v in r.items() if k!='program_ok'} for r in values]
            if numeric(loss)!=numeric(saved['object_loss']):
                raise ValueError('Original completed development measurements changed')
            iterations.append(saved);completed_rounds+=1;last_rows=rows
            sessions.append(submitted_continuation['previous_sessions'][round_number-1])
            if saved['adopted_as_next_parent']:parent_path,parent_rows=Path(record['experience']),rows
            continue
        write(round_folder/'QUEUES.json', queues)

        def inspect_development(task_index, role, baseline=False, parent=False):
            return snapshot.inspect(task_index,role,baseline,parent)

        def inspect_development_experience(index):
            try:
                return teacher_snapshot[index]
            except (ValueError,IndexError) as error:
                raise ToolFeedbackError(str(error)) from error

        teacher_tools = ([Tool('inspect_development_experience',
            'Read an explicitly admitted historical development program and its measured intervention. This is not a held-out task answer or released skill.',
            inspect_development_experience,
            obj(dict(index=dict(type='integer', minimum=0, maximum=len(teacher_summary)-1))),
            dict(type='object'))] if teacher is not None else [])

        baseline_rows = baseline

        def propose_revision(entries, explanation):
            # Parent/library checks stay exact; large evidence is frozen in the
            # public memory snapshot and fully rechecked after the session.
            if digest(parent_path)!=frozen.get(str(parent_path)):
                raise RuntimeError('Frozen candidate parent changed during authoring')
            if proposal or not explanation.strip():
                raise ToolFeedbackError('One content-bound candidate per development round; explanation required')
            if not entries or any(e['kind'] not in kinds or e['role'] not in roles for e in entries):
                raise ToolFeedbackError('Revision must target programs executable by this frozen search mode')
            merged_entries = {(e['role'], e['name']):e for e in parent['entries']}
            for item in entries:
                validate_entry(item)
                merged_entries[(item['role'], item['name'])] = item
            if fingerprint([merged_entries[k] for k in sorted(merged_entries)]) == parent['content_sha256']:
                raise ToolFeedbackError('Unchanged programs are not a development revision')
            path = materialize(entries, output/'candidates'/handle, parent=parent_path)
            content = load(path, allow_candidate=True)['content_sha256']
            frozen[str(path)] = digest(path)
            proposal.update(path=path, content_sha256=content)
            write(path.parent/'RATIONALE.json', dict(explanation=explanation, development_round=round_number,
                parent_sha256=digest(parent_path), parent_content_sha256=parent['content_sha256']))
            return dict(handle=handle, content_sha256=content, released=False)

        def accept(value, seen):
            return (bool(value['state'] == 'ready' and value.get('candidate') == handle and proposal),
                    'A real changed program candidate is required; host runs all development tasks after this session.')

        submitted_this_round = submitted_continuation is not None and round_number == submitted_continuation.get('submitted_round',1)
        if submitted_this_round:
            # The original session remains failed. Only its already committed
            # candidate continues into host evaluation, without another answer.
            session=submitted_continuation['session']
            proposal.update(path=submitted_continuation['path'],
                content_sha256=submitted_continuation['content_sha256'])
        else:
            snapshot=DevelopmentSnapshot(dict(last=last_rows,parent=parent_rows,baseline=baseline),roles,check)
            teacher_snapshot=[teacher.inspect(i) for i in range(len(teacher_summary))] if teacher else []
            check()
            write(round_folder/'PUBLIC_EVIDENCE_SNAPSHOT.json',dict(
                schema='dex-rsi-public-evidence-snapshot-v1',record_sha256=snapshot.identities,
                full_input_check_before_and_after_capture=True,tool_reads='immutable public JSON in host memory',
                full_content_check_before_candidate_evaluation=True,mtime_cache_used=False))
            session = rsi.run(stage='rsi', context=dict(name=plan['name'], development_round=round_number,
                required_development_rounds=5, frozen_programs=parent['entries'],
                development_feedback=rsi.public_feedback(last_rows), object_loss=rsi.object_loss_rows(last_rows),
                batch_analysis_available=True,
                parent_feedback=rsi.public_feedback(parent_rows),queues_basis='Last complete development attempt, including rejected candidates',
                baseline_feedback=rsi.public_feedback(baseline), failure_queue=queues['failure'], success_queue=queues['success'],
                metrics=plan['metrics'], candidate_contract=entry, active_program_kinds=kinds,
                **(dict(development_experience=teacher_summary,
                reuse_contract=dict(bind_to='Current task geometry, hand, interaction stage and allowed feedback',
                    forbidden=['Source-ID dispatch', 'Archived control-answer lookup', 'Direct teacher publication'],
                    acceptance='All development cases are compared; an applicable transferable program must be numerically consumed'))
                   if teacher is not None else {}),
                promotion_evidence=dict(changed_program_required=True,
                    actual_intervention='At least one applicable complete development task must consume changed robot reference/initialization or corrected reference arrays',
                    unchanged_other_tasks_allowed=True,
                    solver_call_only='Execution reuse evidence, not retarget intervention or an improvement claim'),
                search_modes=sorted(search_modes), candidate_handle=handle,
                validation_available_to_agent=False, unseen_test_available_to_agent=False,
                experiment_mode=mode,
                reference_development_api=(dict(
                    entry_names=sorted({json.loads(Path(task['task_plan']).read_text())['reference_development']['procedure_name'] for task in plan['development']}),
                    tools=['observe_reference(start:int, stop:int): current object SE3 and original hand joints for up to 256 frames',
                           'translate_object(object_id:str, translation_m:list[float]): translate this object over the complete clock'],
                    output={'reference_handle':'working_reference'},
                    context_fields=['frame_count','duration_s','object_ids','asset_geometry'],
                    clean_controls='Correct unchanged references must remain correct; perturbation answers and original object trajectories are private')
                    if reference_development else None)),
                tools=teacher_tools+[Tool('analyze_development_batch',
                    'Group observed tool failures across the complete development batch, retain positive cases and exact evidence_ref pointers. These are diagnostic leads, not inferred causes; read exact traces before editing reusable code. No new provider or evaluator calls.',
                    snapshot.analyze_batch,dict(type='object',properties=dict(group=dict(enum=['last','parent','baseline'])),additionalProperties=False),dict(type='object')),
                    Tool('inspect_development', 'Read last attempted development traces (including rejected candidates); optionally choose accepted parent or original baseline.', inspect_development,
                    dict(type='object', properties=dict(task_index=dict(type='integer', minimum=0, maximum=len(baseline)-1),
                        role=dict(enum=roles), baseline=dict(type='boolean'),parent=dict(type='boolean')),
                        required=['task_index','role'], additionalProperties=False), dict(type='object')),
                    Tool('read_development','Read an exact bounded page from the immutable public development snapshot. Use record_index and JSON pointer from evidence_ref/api_ref. No provider/file/evaluator access.',
                        snapshot.read,dict(type='object',properties=dict(record_index=dict(type='integer',minimum=0),path=dict(type='string'),
                            offset=dict(type='integer',minimum=0),limit=dict(type='integer',minimum=1,maximum=2048)),
                            required=['record_index'],additionalProperties=False),dict(type='object')),
                    Tool('propose_revision', 'Merge one revision into the preceding evaluated candidate. Host performs full development evaluation; no publication.',
                        propose_revision, obj(dict(entries=dict(type='array', minItems=1, items=entry),
                        explanation=dict(type='string', minLength=1))),
                        obj(dict(handle=dict(type='string'),content_sha256=dict(type='string'),released=dict(const=False))))],
                output_schema=contract,
                instructions='Improve reusable programs from actual evidence. Start with analyze_development_batch and investigate mechanisms across sources, including counterexamples; a shared error class alone is not a causal explanation. Inspect both failure and success queues: repair failures and retain or improve successful behaviour. inspect_development returns compact stage summaries and api_ref handles; read_development reads the exact retained stage API/context/program fields. Use those actual definitions rather than guessing. For RUA1, adapt observation/estimation/correction procedures from current legal RGB/assets/calibration; define event questions, before/during/after multi-view observations, pass_if/on_fail and recheck the current Sharpa preview after edits. GT development scores are feedback, never task-stage poses or correction vectors. propose_revision returns {handle,content_sha256,released} directly: save its returned handle in the final candidate field and return state ready after successful submission; do not look for candidate/candidate_handle inside the tool return. These API definitions do not grant RSI callable task tools. For stock retarget, preserve the v2 core: a procedure may compute and configure a robot grasp/reference/warm-start recipe before full optimize_solution; it may not change stock sampling or the search budget. Preserve human hand articulation, task intent, physics and original GT. Bind recipes to the current task context instead of copying development source IDs or solved actions. Return one candidate; the host executes the full development set. Validation and test results are unavailable. A rejected candidate is never a released skill.',
                output=round_folder/'session', accept=accept, image_records=lambda:[], image_paths=lambda handles:[],
                max_rounds=plan['max_rounds'], program_wall_s=plan['program_wall_s'])
        sessions.append(dict(round=round_number, status=session['status'],
            **(dict(host_continuation='committed_candidate_after_session_interface_failure',
                    model_ready_observed=False, additional_model_calls=0)
               if submitted_this_round else {})))
        check()
        if (not submitted_this_round and (session.get('status') != 'stage_complete'
                or not proposal or session.get('value', {}).get('candidate') != handle)):
            failure = dict(round=round_number, reason='modification_session_did_not_deliver_candidate')
            break
        rows = batch(plan['development'], proposal['path'], f'development/{handle}', development=True)
        to_parent = rsi.compare(parent_rows, rows, plan['metrics'])
        to_baseline = rsi.compare(baseline, rows, plan['metrics'])
        if plan.get('require_library_consumption'):
            consumed = rsi.library_use(rows, proposal['path'], parent_path,
                output/'development'/handle/'LIBRARY_USE.json')
            frozen.update(consumed['input_sha256'])
            to_parent['library_use_verified'] = consumed['accepted']
            to_parent['program_intervention_verified'] = consumed['intervention_accepted']
            to_parent['accepted'] &= consumed['accepted'] and consumed['intervention_accepted']
        write(output/'development'/handle/'COMPARISON.json', dict(parent=to_parent, baseline=to_baseline))
        completed_rounds += 1
        iterations.append(dict(iteration=round_number, kind='candidate', handle=handle,
            content_sha256=proposal['content_sha256'], parent_content_sha256=parent['content_sha256'],
            object_loss=rsi.object_loss_rows(rows), queues=development_queues(rows),
            comparison_to_parent=to_parent, comparison_to_baseline=to_baseline, released=False))
        last_rows = rows
        adopted = bool(to_parent['accepted'] and to_baseline['non_regression'])
        iterations[-1]['adopted_as_next_parent'] = adopted
        if adopted:
            parent_path, parent_rows = proposal['path'], rows
        save_iterations()

    # No modifying session remains open when merged revalidation/validation begins.
    published = None
    gate = None
    if completed_rounds == 5:
        merged = materialize(load(parent_path, allow_candidate=True)['entries'], output/'merged_candidate',
                             parent=plan['base_release'])
        frozen[str(merged)] = digest(merged)
        rechecked = batch(plan['development'], merged, 'merged_development', development=True)
        merged_gate = rsi.compare(baseline, rechecked, plan['metrics'])
        if plan.get('require_library_consumption'):
            consumed = rsi.library_use(rechecked, merged, plan['base_release'],
                output/'merged_development/LIBRARY_USE.json')
            frozen.update(consumed['input_sha256'])
            merged_gate['library_use_verified'] = consumed['accepted']
            merged_gate['program_intervention_verified'] = consumed['intervention_accepted']
            merged_gate['non_regression'] &= consumed['accepted'] and consumed['intervention_accepted']
            merged_gate['accepted'] &= consumed['accepted'] and consumed['intervention_accepted']
        write(output/'merged_development/COMPARISON.json', merged_gate)
        # Only this terminal candidate sees validation; no revisions follow it.
        before = batch(plan['validation'], plan['base_release'], 'baseline/validation', development=True)
        after = batch(plan['validation'], merged, 'validation/merged', development=True)
        gate = rsi.compare(before, after, plan['metrics'])
        changed=load(merged,allow_candidate=True)['content_sha256']!=load(plan['base_release'])['content_sha256']
        gate['accepted'] = bool(gate['accepted'] and merged_gate['non_regression'] and changed)
        gate['new_program_content'] = changed
        gate.update(candidate_content_sha256=load(merged, allow_candidate=True)['content_sha256'],
            merged_system_validated=True, development_comparison=merged_gate,
            development_rounds=5, terminal_validation_comparisons=1, final_test_used_for_revision=False,
            input_sha256={str(p):digest(p) for folder in ('baseline/development','merged_development',
                'baseline/validation','validation/merged') for p in (output/folder).rglob('RESULT.json')},
            plan_sha256=digest(plan_path))
        write(output/'validation/merged/VALIDATION.json', gate)
        if gate['accepted']:
            published = materialize(load(merged, allow_candidate=True)['entries'], output/'release',
                parent=plan['base_release'], status='released', evidence=output/'validation/merged/VALIDATION.json')
    selected = published or Path(plan['base_release']).resolve()
    write(output/'SELECTION.json', dict(experience=str(selected), experience_sha256=digest(selected),
        kind='validated_new_release' if published else 'unchanged_base_release',
        completed_development_rounds=completed_rounds, modification_session_closed=True,
        final_test_observed_by_modifying_agent=False))
    # Incomplete five-round experiments are explicit failures; do not consume
    # the held-out test merely to manufacture a completed cycle.
    test_rows = batch(plan['test'], selected, 'independent_test', development=False) if completed_rounds == 5 else []
    evaluated_test_rows = [rsi.selected_row(row) for row in test_rows]
    test_use = None
    if plan.get('require_library_consumption') and published and test_rows:
        test_use = rsi.library_use(test_rows, published, plan['base_release'],
            output/'independent_test/LIBRARY_USE.json')
    result = dict(schema='dex-rua-rsi-cycle-v1', mode=mode,
        status=('incomplete_development' if completed_rounds != 5 else 'released' if published else 'no_validated_release'),
        required_development_rounds=5, completed_development_rounds=completed_rounds,
        release=str(published) if published else None, selected_experience=str(selected),
        new_experience_published=bool(published), modification_sessions=sessions,
        development_failure=failure, independent_test_attempted=completed_rounds == 5,
        independent_test_expected=len(plan['test']), independent_test_recorded=len(test_rows),
        independent_test_complete=bool(len(test_rows)==len(plan['test']) and all(
            not r.get('algorithm_returncode', r['returncode']) and r['score']['complete'] and r['score'].get('artifacts_complete') is not False for r in evaluated_test_rows)),
        final_test_feedback_to_revision=False, wall_s=time.time()-started_unix_s, original_failures_retained=True)
    if submitted_continuation is not None:
        result['submitted_candidate_continuation'] = dict(
            receipt=str(submitted_continuation.get('active_receipt_path',output/'HOST_SUBMISSION_CONTINUATION.json')),
            original_session_status='budget_exhausted', model_ready_observed=False,
            original_program_budget_satisfied=submitted_continuation['receipt'].get('original_budget_claimed_satisfied',False), additional_model_calls_for_revision=0,
            infrastructure_continuation=True, original_failed_cycle_preserved=
                submitted_continuation['receipt']['prior_cycle_result'])
    if plan.get('require_library_consumption'):
        result['released_library_reuse_verified'] = bool(test_use and test_use['accepted'] and test_use['uses'])
        result['released_library_any_program_reuse_verified'] = bool(test_use and test_use['uses'] and not test_use['errors'])
        result['test_library_use_is_post_freeze_measurement'] = True
    from .cost import record
    try:
        historical=(submitted_continuation or {}).get('origin_output')
        segment_wall=(time.time()-segment_started_unix_s if historical is not None and historical!=output else result['wall_s'])
        result['cost'] = record(output, wall_s=segment_wall, scope='rsi_current_segment_including_task_batches')
        if historical is not None and historical!=output:
            from .cost import aggregate_attempts
            prior_cost=output/'provenance/COST_ORIGIN.json'
            record(historical,wall_s=segment_started_unix_s-started_unix_s,
                scope='read_only_origin_campaign_before_destination_continuation',output=prior_cost)
            cumulative_path=output/'provenance/COST_CUMULATIVE.json'
            cumulative=aggregate_attempts({str(prior_cost):digest(prior_cost),
                str(output/'provenance/COST.json'):digest(output/'provenance/COST.json')},cumulative_path)
            result['cost_scope']='Current destination segment; origin and cumulative actual receipts are explicit below'
            result['origin_campaign']=str(historical)
            result['cumulative_cost']=dict(receipt=str(cumulative_path),sha256=digest(cumulative_path),summary=cumulative['summary'])
    except Exception as error:
        result['cost'] = dict(wall_s=result['wall_s'], request_accounting_complete=False,
                              token_accounting_complete=False, error_type=type(error).__name__)
    write(output/'RSI.json', result)
    return result
