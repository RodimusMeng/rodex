"""Full-task batch runner shared by development validation and independent use.

Every declared source is attempted. Exceptions remain in the denominator.
The RSI agent sees development feedback only; final test dispatch is host-owned.
"""
from pathlib import Path
import json
import fcntl
import math
import os
import re
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from agent_retarget.rgbd.visual_evidence import digest, write


def task_flow(folder):
    folder = Path(folder)
    path = folder/'provenance/DATAFLOW.json'
    if not path.exists():
        path = folder/'DATAFLOW.json'
    return json.loads(path.read_text()) if path.exists() else None


def selected_repaired_result(flow, task_output, *, returncode, artifacts_complete):
    """Read the explicitly selected full offline repair, never choose by GT loss."""
    if not flow or flow.get('status') != 'repaired_main_path_complete':
        return None
    repair = flow.get('offline_repair_result') or {}
    chosen = repair.get('selected_candidate')
    if not chosen:
        raise ValueError('Repaired main path has no host-selected candidate')
    root = Path(task_output).resolve()
    candidate = Path(chosen).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Selected offline repair is outside this task execution')
    execution = json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not execution.get('full_source_coverage') or not execution.get('independently_replayed') or execution.get('failure'):
        raise ValueError('Selected offline repair lacks full independent replay')
    metric_path = candidate/'metrics/METRICS.json'
    metrics = json.loads(metric_path.read_text())
    peer_path = candidate/'metrics/dexagent/METRICS.json'
    peer = json.loads(peer_path.read_text()) if peer_path.is_file() else None
    for evidence in (metrics, peer):
        for path, signature in (evidence or {}).get('input_sha256', {}).items():
            if digest(path) != signature:
                raise ValueError('Selected offline repair evaluation evidence changed')
    return dict(kind='offline_repair', candidate=str(candidate), returncode=returncode,
        score=dict(complete=True, source_consistent=True, program_ok=returncode == 0,
                   artifacts_complete=artifacts_complete), metrics=metrics, peer_metrics=peer,
        counts_as_independent_source=False)


def validate_resources(value):
    """Host-owned resource bounds; never a program/tool capability."""
    required={'max_parallel_tasks','gpus','minimum_free_memory_mb','shared_work'}
    if (not isinstance(value,dict) or not required<=set(value)
            or set(value)-required-{'allow_busy'}):
        raise ValueError('Explicit host parallelism, GPU identities, memory and shared-work path are required')
    maximum=value['max_parallel_tasks'];gpus=value['gpus'];minimum=value['minimum_free_memory_mb']
    if (type(maximum) is not int or not 1<=maximum<=8 or not isinstance(gpus,list) or not gpus
            or any(type(g) is not int or not 0<=g<8 for g in gpus)
            or len(set(gpus))!=len(gpus) or maximum>len(gpus)):
        raise ValueError('Task concurrency must fit the explicitly allowed unique GPUs')
    if type(minimum) is not int or minimum<=0 or type(value.get('allow_busy',False)) is not bool:
        raise ValueError('Positive explicit memory admission and boolean shared-use permission required')
    shared=value['shared_work']
    if not isinstance(shared,str) or not Path(shared).is_absolute() or not (Path(shared)/'gpu_resources.py').is_file():
        raise ValueError('The existing host GPU lease provider must be explicitly available')
    return dict(max_parallel_tasks=maximum,gpus=list(gpus),minimum_free_memory_mb=minimum,
                shared_work=str(Path(shared).resolve()),allow_busy=value.get('allow_busy',False))


def _isolated_gpu_environment():
    # Remove only inherited device ownership. Preserve scientific profiles,
    # source/runtime PYTHONPATH, model transport and all non-GPU settings.
    env=dict(os.environ)
    for key in ('CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','NVIDIA_VISIBLE_DEVICES','DEX_RGBD_GPU_LEASE'):
        env.pop(key,None)
    return env


def _archive_task(i, task, tasks, item, *, returncode, command, started_unix_s,
                  development, wait_witness=None):
    """The original publication/scoring path, shared by fresh and attached work."""
    flow = task_flow(item/'run')
    published=None;publication_error=None
    if flow is not None:
        existing_exit=item/'run/provenance/PROCESS_EXIT.json'
        if existing_exit.exists():
            prior=json.loads(existing_exit.read_text())
            if (prior.get('case')!=str((item/'run').resolve()) or prior.get('returncode')!=returncode
                    or prior.get('command')!=command or prior.get('source') not in
                    ('host_after_process_wait','archived_host_lease_after_process_wait')):
                raise ValueError('Existing publication process exit belongs to another task or wait')
            if prior.get('wait_witness'):
                witness=Path(prior['wait_witness'])
                if witness!=item/'GPU_LEASE.json' or digest(witness)!=prior.get('wait_witness_sha256'):
                    raise ValueError('Existing publication wait witness changed')
                measured=json.loads(witness.read_text())
                if measured.get('state') not in ('complete','failed') or measured.get('returncode')!=returncode:
                    raise ValueError('Existing publication wait witness is not terminal')
            elif prior['source']=='archived_host_lease_after_process_wait':
                raise ValueError('Archived publication process exit lacks its wait witness')
        try:
            from .publication import record_exit,publish
            exit_record=(existing_exit if existing_exit.exists() else
                record_exit(item/'run',returncode,command,wait_witness=wait_witness))
            published=publish(item/'run',process_exit=exit_record)
        except Exception as exc:
            publication_error=type(exc).__name__
            write(item/'run/provenance/PUBLICATION_ERROR.json',dict(error_type=type(exc).__name__,
                error=str(exc),process_returncode=returncode,delivery_complete=False))
    first = [] if flow is None else [s for s in flow['stages'] if s['stage'] == 'independent_evaluation'
                                   and s.get('group') == 'first_attempt']
    candidates = first[-1]['candidates'] if first else []
    full = [c for c in candidates if c.get('complete')]
    # The CLI's expected rc=1 for an explicit negative/unknown outcome is not
    # an infrastructure crash. Original per-program errors remain in session.
    process_ok=returncode==0 or bool(returncode==1 and published
        and not published['infrastructure_or_execution_error'])
    score = dict(complete=bool(full), source_consistent=bool(flow and flow.get('first_attempt_status') == 'stage_complete'),
                 program_ok=process_ok,
                 artifacts_complete=bool(published and published['delivery_complete']))
    if flow and flow.get('execution_route')=='native_dynamics':
        score.update(complete=bool(published and published['execution_artifacts_complete']),
                     source_consistent=flow.get('source_review_outcome')=='preserved')
    metric = json.loads(Path(full[0]['metrics']).read_text()) if len(full) == 1 else None
    peer = (json.loads(Path(full[0]['peer_metrics']).read_text())
            if len(full)==1 and full[0].get('peer_metrics') else None)
    recovered=[] if flow is None else [s for s in flow['stages'] if s['stage']=='independent_evaluation' and s.get('group')=='recovery']
    recoveries=[]
    for stage in recovered:
        cycle=stage.get('revision',0)
        completed=[c for c in stage['candidates'] if c.get('complete')]
        measured=json.loads(Path(completed[0]['metrics']).read_text()) if len(completed)==1 else None
        original=(json.loads(Path(completed[0]['peer_metrics']).read_text())
            if len(completed)==1 and completed[0].get('peer_metrics') else None)
        status=next((s['state'] for s in reversed(flow['stages']) if
            s['stage']=='retarget_continuation' and s.get('revision',0)==cycle),None)
        recoveries.append(dict(cycle=cycle,metrics=measured,peer_metrics=original,
            score=dict(complete=bool(completed),source_consistent=status=='stage_complete',
                counts_as_independent_source=False)))
    latest=recoveries[-1] if recoveries else dict(score=dict(complete=False,source_consistent=False,
        counts_as_independent_source=False),metrics=None,peer_metrics=None)
    revisions=[]
    for stage in ([] if flow is None else flow['stages']):
        if stage['stage'] != 'independent_evaluation' or stage.get('group') != 'reference_revision':
            continue
        completed=[c for c in stage['candidates'] if c.get('complete')]
        revised_metric=json.loads(Path(completed[0]['metrics']).read_text()) if len(completed)==1 else None
        revised_peer=(json.loads(Path(completed[0]['peer_metrics']).read_text())
            if len(completed)==1 and completed[0].get('peer_metrics') else None)
        revisions.append(dict(revision=stage['revision'],
            score=dict(complete=bool(completed),source_consistent=stage.get('source_consistent',False)),
            metrics=revised_metric,peer_metrics=revised_peer,counts_as_independent_source=False))
    row = dict(name=task['name'], source_id=task['source_id'], returncode=returncode,
        status=flow['status'] if flow else 'infrastructure_error', score=score, metrics=metric,peer_metrics=peer,
        retarget_execution_outcome=flow.get('retarget_execution_outcome') if flow else None,
        source_review_outcome=flow.get('source_review_outcome') if flow else None,
        offline_repair_status=flow.get('offline_repair_status') if flow else None,
        retarget_conditioning=flow.get('retarget_conditioning') if flow else None,
        recovery=latest,recoveries=recoveries,
        reference_revisions=revisions,
        cost=flow.get('cost') if flow else None,
        publication_error_type=publication_error,
        wall_s=time.time()-started_unix_s, task_output=str(item/'run'),
        task_result=str(item/'RESULT.json'),
        counts_as_independent_source=task['source_id'] not in {r['source_id'] for r in tasks[:i]}, development=development)
    selected = selected_repaired_result(flow, item/'run', returncode=returncode,
        artifacts_complete=bool(published and published['delivery_complete']))
    if selected is not None:
        row['selected_result'] = selected
        row['repaired_main_path_complete'] = True
    evidence = {str(p):digest(p) for p in (item/'run').rglob('*.json') if p.is_file()}
    selected_metrics = [] if selected is None else [selected['metrics'], selected['peer_metrics']]
    for measured in selected_metrics+[metric,peer]+[r[k] for r in recoveries+revisions for k in ('metrics','peer_metrics')]:
        for path, signature in (measured or {}).get('input_sha256',{}).items():
            if digest(path) != signature:
                raise ValueError('Full-task evaluation input changed before batch archival')
            evidence[path] = signature
    for path in [item/'PLAN.json', item/'TASK_PROCESS.json', item/'TASK_EXIT.json',
                 item.parent/'BATCH_INPUT.json', *([item/'GPU_LEASE.json'] if (item/'GPU_LEASE.json').exists() else [])]:
        evidence[str(path)] = digest(path)
    write(item/'RESULT.json', dict(row, input_sha256=evidence))
    return row


def _process_identity(pid, *, proc=Path('/proc')):
    """Kernel identity for attachment; a PID alone is never an identity."""
    if not (proc/'self/stat').is_file():
        raise RuntimeError('Attaching a live batch task requires Linux /proc identity evidence')
    try:
        fields=(proc/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        ticks=int(fields[19])
        boot=int(next(line.split()[1] for line in (proc/'stat').read_text().splitlines()
                      if line.startswith('btime ')))
        command=[os.fsdecode(x) for x in (proc/str(pid)/'cmdline').read_bytes().split(b'\0') if x]
        return dict(pid=pid,command=command,start_ticks=ticks,state=fields[0],
            started_unix_s=boot+ticks/os.sysconf('SC_CLK_TCK'),
            boot_id=(proc/'sys/kernel/random/boot_id').read_text().strip())
    except (FileNotFoundError,ProcessLookupError):
        return None


def _same_process(record, identity):
    if identity is None or identity['state']=='Z':
        return False
    if identity['command']!=record['command']:
        raise ValueError('Task PID belongs to a different command; refusing attachment')
    prior=record.get('process_identity')
    if prior is not None:
        if any(identity[k]!=prior[k] for k in ('pid','start_ticks','boot_id')):
            raise ValueError('Task PID start identity changed; refusing attachment')
    else:
        # Old receipts were written immediately after Popen. /proc btime is
        # integral seconds; allow that resolution and receipt-writing latency,
        # never an arbitrary hours-old PID with the same command.
        if abs(identity['started_unix_s']-record['started_unix_s'])>2:
            raise ValueError('Legacy task PID start time differs from its launch receipt')
    return True


def _task_paths(output, i, task, development, resources):
    label=re.sub(r'[^\w-]+','_',task['name'].strip()).strip('_-')
    if not label:raise ValueError('Every batch task requires a meaningful directory name')
    item=output/f'{i:03d}_{label[:60]}'
    command=[sys.executable,'-m','agent_retarget.rua.batch','--task-plan',str(item/'PLAN.json'),
             '--output',str(item/'run')]
    if development:command.append('--development')
    actual=command
    if resources is not None:
        actual=[sys.executable,'-m','agent_retarget.rgbd.gpu_lease',
            '--shared-work',resources['shared_work'],'--lease-scope','node',
            '--gpus',','.join(map(str,resources['gpus'])),
            '--minimum-free-memory-mb',str(resources['minimum_free_memory_mb']),
            '--label',f'rsi_batch_{output.name}_{i:03d}_{label[:32]}',
            '--status',str(item/'GPU_LEASE.json')]
        if resources['allow_busy']:actual.append('--allow-busy')
        actual+=['--',*command]
    return item,command,actual


def _check_receipt(item, task, experience, plan, command, actual, resources):
    record=json.loads((item/'TASK_PROCESS.json').read_text())
    expected=dict(command=actual,task_command=command,source_id=task['source_id'],
        task_plan_sha256=digest(item/'PLAN.json'),original_plan=str(Path(task['task_plan']).resolve()),
        original_plan_sha256=digest(task['task_plan']),library_sha256=digest(experience),host_resources=resources)
    if any(record.get(k)!=v for k,v in expected.items()) or json.loads((item/'PLAN.json').read_text())!=plan:
        raise ValueError('Existing task process, source, plan or library does not match the frozen batch')
    if (type(record.get('pid')) is not int or record['pid']<=0
            or type(record.get('started_unix_s')) not in (int,float)
            or not math.isfinite(record['started_unix_s']) or not 0<record['started_unix_s']<=time.time()):
        raise ValueError('Existing task lacks a valid launch identity and wall-clock origin')
    return record


def _terminal_exit(item, record, *, create=False):
    """Use real wait receipts, including a lease child's wait after host death."""
    lease_path=item/'GPU_LEASE.json'
    lease=None
    if record['host_resources'] is not None:
        lease=json.loads(lease_path.read_text())
        resources=record['host_resources'];actual=record['command']
        code=lease.get('returncode')
        if (type(code) is not int or lease.get('state')!=('complete' if code==0 else 'failed')
                or lease.get('label')!=actual[actual.index('--label')+1]
                or lease.get('lease_scope')!='node'
                or lease.get('reserved_gpu_indices')!=sorted(resources['gpus'])
                or lease.get('allow_busy')!=resources['allow_busy']
                or lease_path.stat().st_mtime<record['started_unix_s']-1):
            raise RuntimeError('Task exit lacks a matching terminal GPU lease child.wait receipt')
    path=item/'TASK_EXIT.json'
    if path.is_file():
        ended=json.loads(path.read_text())
        if (any(ended.get(k)!=record[k] for k in ('pid','command','task_command'))
                or type(ended.get('returncode')) is not int
                or ended.get('source') not in ('host_after_process_wait','terminal_lease_after_child_wait')
                or type(ended.get('ended_unix_s')) not in (int,float)
                or not math.isfinite(ended['ended_unix_s'])
                or ended['ended_unix_s']<record['started_unix_s']
                or ended['ended_unix_s']>time.time()+1
                or (lease is not None and ended['returncode']!=lease['returncode'])):
            raise ValueError('Task exit witness does not match the original process and terminal lease')
        witness=None
        if ended['source']=='terminal_lease_after_child_wait':
            if (lease is None or ended.get('wait_witness')!=str(lease_path)
                    or ended.get('wait_witness_sha256')!=digest(lease_path)):
                raise ValueError('Archived task wait witness changed')
            witness=lease_path
        return ended['returncode'],witness
    if lease is None:
        raise RuntimeError('No authoritative task exit receipt; refusing to restart or guess a return code')
    if create:
        write(path,dict(pid=record['pid'],command=record['command'],task_command=record['task_command'],
            returncode=lease['returncode'],source='terminal_lease_after_child_wait',
            ended_unix_s=lease_path.stat().st_mtime,wait_witness=str(lease_path),
            wait_witness_sha256=digest(lease_path)))
    return lease['returncode'],lease_path


def _saved_result(item, task, tasks, i, development, record):
    saved=json.loads((item/'RESULT.json').read_text())
    code,_=_terminal_exit(item,record)
    expected=dict(name=task['name'],source_id=task['source_id'],returncode=code,development=development,
        task_output=str(item/'run'),task_result=str(item/'RESULT.json'),
        counts_as_independent_source=task['source_id'] not in {r['source_id'] for r in tasks[:i]})
    if any(saved.get(k)!=v for k,v in expected.items()) or not isinstance(saved.get('score'),dict):
        raise ValueError('Saved task result does not identify this source and actual process exit')
    evidence=saved.get('input_sha256')
    if not evidence or any(digest(path)!=signature for path,signature in evidence.items()):
        raise ValueError('Saved task result has missing or changed evidence; refusing reuse')
    # Legacy results predate task-level receipt bindings, but must still bind
    # the actual dataflow whose complete arrays were scored by the same host.
    flow_path=item/'run/provenance/DATAFLOW.json'
    if not flow_path.is_file():flow_path=item/'run/DATAFLOW.json'
    if saved['score'].get('complete') and evidence.get(str(flow_path))!=digest(flow_path):
        raise ValueError('Saved complete result does not bind its actual full-task dataflow')
    return {k:v for k,v in saved.items() if k!='input_sha256'}


def run_batch(tasks, experience, output, *, development=False, resources=None, resume=False):
    """Attach the identical frozen batch, never restart an existing attempt.

    For legacy hosts without batch.lock, the caller must first establish that
    the prior host has exited. The RSI continuation entry owns that authority;
    this lock additionally excludes all new batch hosts.
    """
    from .experience import load
    load(experience, allow_candidate=development)
    resource_plan=validate_resources(resources) if resources is not None else None
    if resource_plan is None and not os.environ.get('DEX_RGBD_GPU_LEASE'):
        raise RuntimeError('Full-task batches require the host GPU lease; no private scheduler')
    if resource_plan is not None:
        signatures=[digest(t['task_plan']) for t in tasks]
        if len(signatures)!=len(set(signatures)):
            raise ValueError('An explicit task batch cannot dispatch the same frozen task twice')
    output=Path(output).resolve()
    if resume:
        if not (output/'BATCH_INPUT.json').is_file():
            raise ValueError('Resume requires an existing frozen BATCH_INPUT; it cannot create a batch')
    else:output.mkdir(parents=True,exist_ok=False)
    with (output/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run_batch_locked(tasks,experience,output,development,resource_plan,resume)


def _run_batch_locked(tasks, experience, output, development, resource_plan, resume):
    frozen={str(Path(t['task_plan']).resolve()):digest(t['task_plan']) for t in tasks}
    frozen[str(Path(experience).resolve())]=digest(experience)
    inputs=dict(tasks=tasks,experience_sha256=digest(experience),input_sha256=frozen,
                development=development,host_resources=resource_plan)
    if resume:
        if json.loads((output/'BATCH_INPUT.json').read_text())!=inputs:
            raise ValueError('Resume tasks, library, development mode, resources or frozen input hashes changed')
    else:write(output/'BATCH_INPUT.json',inputs)
    frozen[str(output/'BATCH_INPUT.json')]=digest(output/'BATCH_INPUT.json')
    rows_by_index={};states=[dict(index=i,name=t['name'],source_id=t['source_id'],state='pending') for i,t in enumerate(tasks)]
    guard=threading.Lock();attachments={}

    # Check every existing item before starting even a single pending task.
    # An ambiguous launch (directory but no receipt) is not a pending task.
    if resume:
        previous=json.loads((output/'BATCH.json').read_text()) if (output/'BATCH.json').is_file() else {}
        prior_states={row['index']:row['state'] for row in previous.get('progress',[])}
        for i,task in enumerate(tasks):
            item,command,actual=_task_paths(output,i,task,development,resource_plan)
            if not item.exists():
                if prior_states.get(i,'pending')!='pending':
                    raise ValueError('Previously started task directory is missing; refusing redispatch')
                continue
            plan=json.loads(Path(task['task_plan']).read_text());plan['experience']=str(Path(experience).resolve())
            record=_check_receipt(item,task,experience,plan,command,actual,resource_plan)
            if (item/'RESULT.json').exists():
                rows_by_index[i]=_saved_result(item,task,tasks,i,development,record)
                states[i].update(state='finished',returncode=rows_by_index[i]['returncode'],reused=True)
                continue
            identity=None
            if (item/'TASK_EXIT.json').is_file():
                _terminal_exit(item,record)
            else:
                identity=_process_identity(record['pid'])
                if not _same_process(record,identity):_terminal_exit(item,record)
            attachments[i]=(record,digest(item/'TASK_PROCESS.json'),identity)
            states[i].update(state='attaching',pid=record['pid'])

    def progress(index=None,**fields):
        with guard:
            if index is not None:states[index].update(fields)
            ordered=[rows_by_index[i] for i in sorted(rows_by_index)]
            write(output/'BATCH.json',dict(rows=ordered,expected=len(tasks),attempted=len(ordered),
                started=sum(s['state']!='pending' for s in states),complete=len(ordered)==len(tasks),
                progress=states,source_denominator=len({t['source_id'] for t in tasks}),
                task_denominator=len(tasks),scientific_success_claimed=False))

    progress()

    def execute_task(i,task):
        if any(digest(p)!=h for p,h in frozen.items()):raise ValueError('Frozen batch inputs changed')
        item,command,actual=_task_paths(output,i,task,development,resource_plan)
        if i in attachments:
            record,signature,initial_identity=attachments[i]
            write(item/'TASK_ATTACHMENT.json',dict(task_process_sha256=signature,pid=record['pid'],
                observed_identity=initial_identity,attached_unix_s=time.time(),
                original_started_unix_s=record['started_unix_s'],physical_execution_repeated=False))
            while not (item/'TASK_EXIT.json').is_file():
                if digest(item/'TASK_PROCESS.json')!=signature:
                    raise ValueError('Attached task launch receipt changed')
                if not _same_process(record,_process_identity(record['pid'])):break
                time.sleep(1)
            if any(digest(p)!=h for p,h in frozen.items()):raise ValueError('Frozen batch inputs changed')
            code,witness=_terminal_exit(item,record,create=True)
            progress(i,state='archiving_existing_execution',returncode=code)
            return dict(returncode=code,command=command,
                started_unix_s=record['started_unix_s'],wait_witness=witness)
        plan=json.loads(Path(task['task_plan']).read_text());plan['experience']=str(Path(experience).resolve())
        item.mkdir();write(item/'PLAN.json',plan)
        started_unix_s=time.time()
        options=(dict(stdin=subprocess.DEVNULL,env=_isolated_gpu_environment(),start_new_session=True)
                 if resource_plan is not None else {})
        with (item/'process.log').open('x') as log:
            process=subprocess.Popen(actual,stdout=log,stderr=subprocess.STDOUT,**options)
            identity=_process_identity(process.pid) if sys.platform.startswith('linux') else None
            write(item/'TASK_PROCESS.json',dict(pid=process.pid,command=actual,task_command=command,
                source_id=task['source_id'],task_plan_sha256=digest(item/'PLAN.json'),
                original_plan=str(Path(task['task_plan']).resolve()),original_plan_sha256=digest(task['task_plan']),
                library_sha256=digest(experience),started_unix_s=started_unix_s,process_identity=identity,
                host_resources=resource_plan,inherited_gpu_binding_removed=resource_plan is not None))
            progress(i,state='waiting_or_running_under_task_lease' if resource_plan else 'running',
                pid=process.pid,command=command)
            process.wait()
        write(item/'TASK_EXIT.json',dict(pid=process.pid,returncode=process.returncode,command=actual,
            task_command=command,source='host_after_process_wait',ended_unix_s=time.time()))
        _terminal_exit(item,json.loads((item/'TASK_PROCESS.json').read_text()))
        progress(i,state='archiving_execution',returncode=process.returncode)
        return dict(returncode=process.returncode,command=command,started_unix_s=started_unix_s)

    def archive_task(i,task,receipt):
        item,_,_=_task_paths(output,i,task,development,resource_plan)
        return _archive_task(i,task,tasks,item,development=development,**receipt)

    def completed(i,task,future):
        try:row=future.result()
        except Exception as exc:
            # Keep faults in the denominator. Never overwrite an existing
            # scientific result or turn an attachment fault into a rerun.
            item,_,_=_task_paths(output,i,task,development,resource_plan)
            row=dict(name=task['name'],source_id=task['source_id'],returncode=1,
                status='infrastructure_error',score=dict(complete=False,source_consistent=False,
                    program_ok=False,artifacts_complete=False),metrics=None,peer_metrics=None,
                recoveries=[],recovery={},reference_revisions=[],cost=None,wall_s=None,
                task_output=str(item/'run'),task_result=str(item/'RESULT.json'),
                counts_as_independent_source=task['source_id'] not in {r['source_id'] for r in tasks[:i]},
                development=development,error_type=type(exc).__name__,error=str(exc))
            if resume:
                write(item/'RESUME_ERROR.json',dict(row,physical_execution_repeated=False))
            else:write(item/'RESULT.json',dict(row,input_sha256={}))
        with guard:rows_by_index[i]=row
        progress(i,state='finished',returncode=row['returncode'],task_status=row['status'])

    indices=[i for i in range(len(tasks)) if i not in rows_by_index]
    # Already-running children occupy the same concurrency slots before any
    # pending work is submitted. The existing GPU lease remains the allocator.
    indices.sort(key=lambda i:i not in attachments)
    if resource_plan is None:
        for i in indices:
            row=archive_task(i,tasks[i],execute_task(i,tasks[i]))
            with guard:rows_by_index[i]=row
            progress(i,state='finished',returncode=row['returncode'],task_status=row['status'])
    else:
        # The child has exited and released its GPU lease before publication,
        # hashing and scoring. Those CPU/IO operations must not occupy a GPU
        # dispatch slot, but remain bounded and required before final delivery.
        with ThreadPoolExecutor(max_workers=resource_plan['max_parallel_tasks']) as executor, \
                ThreadPoolExecutor(max_workers=min(2,resource_plan['max_parallel_tasks'])) as archives:
            executing={executor.submit(execute_task,i,tasks[i]):i for i in indices}
            archiving={}
            while executing or archiving:
                ready,_=wait(set(executing)|set(archiving),return_when=FIRST_COMPLETED)
                for future in ready:
                    if future in executing:
                        i=executing.pop(future)
                        try:receipt=future.result()
                        except Exception:completed(i,tasks[i],future)
                        else:archiving[archives.submit(archive_task,i,tasks[i],receipt)]=i
                    else:
                        i=archiving.pop(future);completed(i,tasks[i],future)
    return [rows_by_index[i] for i in range(len(tasks))]


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--task-plan', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--development', action='store_true')
    a = p.parse_args()
    from .pipeline import pipeline
    result = pipeline(a.task_plan, a.output, development=a.development)
    # A legitimate unsuccessful manipulation is not an infrastructure crash.
    if result['status'] == 'infrastructure_or_execution_error':
        raise SystemExit(1)
