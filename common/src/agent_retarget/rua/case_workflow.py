"""Run a dependency graph of case-workbench commands across model turns."""
from pathlib import Path
import hashlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from agent_retarget.common import dump
from .case_workbench import CaseWorkbench, NAME, file_hash, relative_path
from .observe import obj
from .program import Tool, ToolFeedbackError


ID = re.compile(r'^[a-zA-Z0-9_-]{1,48}$')


def _read(path):
    return json.loads(path.read_text())


def _validate(steps, possible_inputs):
    by_id = {step['id']: step for step in steps}
    if len(by_id) != len(steps) or any(not ID.fullmatch(name) for name in by_id):
        raise ToolFeedbackError('Use a distinct short node ID for each command.')
    for name, step in by_id.items():
        parents = step['depends_on']
        if len(set(parents)) != len(parents) or not set(parents) <= by_id.keys() - {name}:
            raise ToolFeedbackError(f'{name} has a duplicate, unknown or self dependency.')
        outputs = step['outputs']
        if len(outputs) != len(set(outputs)):
            raise ToolFeedbackError(f'{name} declares the same output more than once.')
        inputs = step['inputs']
        if not set(inputs) <= possible_inputs:
            raise ToolFeedbackError(f'{name} must select actual handles from inspect_case_workspace.')
        aliases = set()
        for edge in step['artifacts']:
            alias = edge['as_input']
            if (edge['node'] not in parents or edge['path'] not in by_id[edge['node']]['outputs']
                    or not NAME.fullmatch(alias) or alias in {*possible_inputs, *aliases}):
                raise ToolFeedbackError(f'{name} needs a declared output from a direct dependency and a distinct alias.')
            aliases.add(alias)
    remaining = set(by_id)
    while remaining:
        ready = {name for name in remaining if not remaining.intersection(by_id[name]['depends_on'])}
        if not ready:
            raise ToolFeedbackError('The commands form a cycle. Break it before starting the workflow.')
        remaining.difference_update(ready)


def start(bench, steps, reason, parallel=2, expected_input_digests=None, attempt_id=None):
    available = bench.inputs()
    _validate(steps, available.keys())
    used = {handle for step in steps for handle in step['inputs']}
    code = {script for step in steps for script in step['code_files']}
    if 'task_card.json' in available:
        used.add('task_card.json')
    expected = dict(expected_input_digests or {})
    if expected.keys() - used:
        raise ToolFeedbackError('Only bind digests for inputs used by this workflow.')
    if not reason.strip() or any(not step['reason'].strip() for step in steps):
        raise ToolFeedbackError('State the question for the workflow and each command.')
    if any(step.get('phase_id') for step in steps):
        if 'task_card.json' not in available:
            raise ToolFeedbackError('This role has no reviewed task card for phase-bound work.')
        phases = {r['id'] for r in _read(available['task_card.json'][0])['card']['phases']}
        if bad := {step.get('phase_id') for step in steps} - phases - {None}:
            raise ToolFeedbackError(f'Unknown current semantic phases: {sorted(bad)}.')
    root = bench.root/'workflows'
    root.mkdir(parents=True, exist_ok=True)
    # Validate and snapshot everything before the first possible dispatch.
    with tempfile.TemporaryDirectory(dir=root, prefix='.prepare-') as temp:
        staging = Path(temp)/'workflow'
        staging.mkdir()
        inputs = {}
        for key in sorted(used):
            path, binding = available[key]
            witnessed = (binding or {}).get('sha256')
            if witnessed is not None and key in expected and witnessed != expected[key]:
                raise ToolFeedbackError(f'{key} changed. Refresh the workspace and inspect the new input.')
            signature=file_hash(path)
            required=witnessed or expected.get(key)
            if required is not None and required!=signature:
                raise ToolFeedbackError(f'{key} differs from its sealed workflow input.')
            inputs[key]=dict(binding or {},sha256=signature,bytes=path.stat().st_size)
        scripts = {}
        for name in sorted(code):
            path = relative_path(bench.work, name)
            if not path.is_file():
                raise ToolFeedbackError(f'Write the declared case script {name} first.')
            scripts[name]=dict(sha256=file_hash(path),bytes=path.stat().st_size)
        for step in steps:
            for name in step['outputs']:
                relative_path(staging, name)
        from .session import implementation_identity
        request=dict(steps=steps, reason=reason, parallel=parallel, inputs=inputs, code=scripts,
                     attempt_id=attempt_id, implementation=implementation_identity(),role_scope=str(root.resolve()),
                     executable=str(Path(sys.executable).resolve()))
        identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        handle=identity[:24]
        folder=root/handle
        with (root/'.dispatch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if folder.exists():
                if _read(folder/'REQUEST.json') != request:
                    raise ValueError('Workflow handle conflicts with a different sealed request')
                result=poll(bench,handle)
                if result['status']=='launch_interrupted' and result.get('nodes')=={}:
                    # Older runners published a terminal graph even when Popen failed.
                    (folder/'RESULT.json').replace(folder/'LAUNCH_INTERRUPTED.json')
                    result['status']='driver_interrupted'
                if result['status']=='driver_interrupted':
                    # Driver reconciles each deterministic node job before dispatch.
                    launched=_launch_driver(folder)
                    return dict(workflow=handle,status='resuming' if launched else 'driver_interrupted',reused=True)
                return dict(result,reused=True)
            from .sealed_workbench import begin_inputs, end_inputs
            binding_scope = begin_inputs()
            try:
                for key,row in inputs.items():
                    bench.snapshot(available[key][0], staging/'inputs'/key, row['sha256'])
                for name,row in scripts.items():
                    bench.snapshot(relative_path(bench.work,name),relative_path(staging/'code',name),row['sha256'])
                dump(staging/'REQUEST.json', request)
                staging.rename(folder)
            except BaseException:
                from .sealed_workbench import discard_private_inputs
                discard_private_inputs(bench.root, staging)
                raise
            finally:
                end_inputs(binding_scope)
            launched=_launch_driver(folder)
    return dict(workflow=handle, status='scheduled' if launched else 'driver_interrupted', phases=sorted({x['phase_id'] for x in steps if x.get('phase_id')}))


def _launch_driver(folder):
    src = Path(__file__).resolve().parents[2]
    bootstrap = ('import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                 'from agent_retarget.rua.case_workflow import drive; drive(Path(sys.argv[2]))')
    try:
        with (folder/'DRIVER.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,'-B','-c',bootstrap,str(src),str(folder)],
                start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    except OSError as error:
        dump(folder/'LAUNCH_INTERRUPTED.json',dict(status='launch_interrupted',errno=error.errno,nodes={}))
        return False
    dump(folder/'DISPATCHED_DRIVER.json',dict(pid=process.pid))
    return True


def _node_job(folder, name):
    return hashlib.sha256(f'{folder.name}/{name}'.encode()).hexdigest()[:24]


def drive(folder):
    with (folder/'.driver.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not (folder/'RESULT.json').exists():
            dump(folder/'DRIVER.json',dict(pid=os.getpid()))
            _drive(folder)


def _drive(folder):
    request = _read(folder/'REQUEST.json')
    bench = CaseWorkbench(folder.parents[2], dict, dict, dict)
    steps = {step['id']: step for step in request['steps']}
    state = {name: dict(status='pending', job=_node_job(folder, name)) for name in steps}
    for name,row in state.items():
        job=bench.jobs/row['job']
        if (job/'REQUEST.json').is_file():
            row['status']=bench.job_status(job)
        elif job.exists():
            row['status']='incomplete_reservation'
    published = None
    while pending := [k for k,v in state.items() if v['status'] in ('pending','running')]:
        for name in pending:
            current = state[name]
            if current['status'] == 'running':
                verdict = bench.poll(current['job'])
                current.update(status=verdict['status'])
                if verdict['status'] != 'running':
                    current['elapsed_s'] = verdict.get('elapsed_s')
            if current['status'] != 'pending':
                continue
            step = steps[name]
            dependencies = {d:state[d]['status'] for d in step['depends_on']}
            failed = {d:status for d,status in dependencies.items() if status not in ('pending','running','completed')}
            if failed:
                current.update(status='blocked', dependencies=failed)
                continue
            if (any(status != 'completed' for status in dependencies.values())
                    or sum(row['status']=='running' for row in state.values()) >= request['parallel']):
                continue
            handles = list(step['inputs'])
            if 'task_card.json' in request['inputs']:
                handles.append('task_card.json')
            declared = {key: dict(request['inputs'][key],path=folder/'inputs'/key) for key in handles}
            try:
                for edge in step['artifacts']:
                    upstream = bench.job(state[edge['node']]['job'])
                    output = relative_path(upstream/'artifacts',edge['path'])
                    signature = _read(upstream/'RESULT.json')['artifact_sha256'][edge['path']]
                    declared[edge['as_input']] = dict(path=output,sha256=signature)
                scripts = {key:relative_path(folder/'code',key) for key in step['code_files']}
                if any(file_hash(value)!=request['code'][key]['sha256'] for key,value in scripts.items()):
                    raise ToolFeedbackError('A workflow script differs from the selected version.')
                child = CaseWorkbench(folder.parents[2], lambda: declared, dict, dict)
                scratch = folder/'scratch'/name
                scratch.mkdir(parents=True,exist_ok=True)
                returned = child.launch(step['argv'],list(declared),scripts,step['reason'],step.get('timeout_s',300),0,
                    step.get('phase_id'),reserved_job=current['job'],work_directory=scratch,declared_outputs=step['outputs'])
                current.update(status=returned['status'])
            except (ValueError,OSError,KeyError) as exc:
                current.update(status='input_unavailable', feedback=str(exc) if isinstance(exc,ToolFeedbackError)
                               else 'A frozen dependency or case input is unavailable. Inspect the node receipts.')
        if state != published:
            dump(folder/'STATUS.json',dict(status='running',nodes=state))
            published = {name:dict(row) for name,row in state.items()}
        if any(row['status'] in ('pending','running') for row in state.values()):
            time.sleep(.15)
    dump(folder/'RESULT.json',dict(status='completed' if all(r['status']=='completed' for r in state.values())
                                 else 'needs_attention',nodes=state))


def poll(bench, workflow, wait_s=0):
    if not re.fullmatch('[a-f0-9]{24}', workflow):
        raise ToolFeedbackError('Use the handle returned by run_case_workflow.')
    folder = bench.root/'workflows'/workflow
    if not (folder/'REQUEST.json').is_file():
        raise ToolFeedbackError('The workflow is unavailable in this case.')
    records = {name:folder/f'{name}.json' for name in ('RESULT','STATUS','DRIVER')}
    deadline = time.monotonic()+wait_s
    while not records['RESULT'].is_file() and time.monotonic()<deadline:
        time.sleep(min(.15,max(0,deadline-time.monotonic())))
    if records['RESULT'].is_file():
        return dict(workflow=workflow, **_read(records['RESULT']))
    result = _read(records['STATUS']) if records['STATUS'].is_file() else dict(status='scheduled',nodes={})
    for record in (records['DRIVER'], folder/'DISPATCHED_DRIVER.json'):
        if not record.is_file():
            continue
        pid = _read(record)['pid']
        try:
            args = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except (FileNotFoundError,ProcessLookupError):
            continue
        if args[-1:] == [os.fsencode(folder)]:
            return dict(workflow=workflow, **result)
    if records['RESULT'].is_file():
        return dict(workflow=workflow, **_read(records['RESULT']))
    result['status'] = 'driver_interrupted'
    result['next'] = 'Resubmit the same graph and inputs to recover its original node jobs.'
    for name,row in result['nodes'].items():
        if (bench.jobs/row['job']/'REQUEST.json').is_file():
            row['status'] = bench.job_status(bench.jobs/row['job'])
    return dict(workflow=workflow, **result)


def recovery(bench):
    pending, recent = [], []
    root = bench.root/'workflows'
    for request in sorted(root.glob('*/REQUEST.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        handle = request.parent.name
        value = poll(bench, handle)
        target = pending if value['status'] in ('scheduled','running') else recent
        if len(target) < 4:
            target.append(dict(workflow=handle,status=value['status'],reason=_read(request)['reason'],
                               nodes={name:record['status'] for name,record in value['nodes'].items()}))
        if len(pending)==len(recent)==4:
            break
    return pending + recent


def tools(bench, *, attempt_keys=True):
    word = dict(type='string',minLength=1,maxLength=120)
    name = dict(type='string',pattern=ID.pattern)
    path = dict(type='string',minLength=1,maxLength=400)
    def array(schema, maximum, minimum=0):
        return dict(type='array',items=schema,minItems=minimum,maxItems=maximum)
    step = obj(dict(id=name,argv=array(path,48,1),reason=word,inputs=array(word,30),code_files=array(path,16),
                    depends_on=array(name,12), outputs=array(path,16),
                    artifacts=array(obj(dict(node=name,path=path,as_input=word)),16)))
    step['properties'].update(phase_id=word,timeout_s=dict(type='number',minimum=1,maximum=3600))
    schema = obj(dict(steps=array(step,12,1),reason=word))
    schema['properties']['parallel'] = dict(type='integer',minimum=1,maximum=4)
    schema['properties']['expected_input_digests'] = dict(type='object',maxProperties=48,
        additionalProperties=dict(type='string',pattern='^[a-f0-9]{64}$'))
    if attempt_keys:
        schema['properties']['attempt_id']=dict(type='string',minLength=1,maxLength=96)
    def run_case_workflow(steps, reason, parallel=2, expected_input_digests=None,attempt_id=None):
        return start(bench,steps,reason,parallel,expected_input_digests,attempt_id)
    def poll_case_workflow(workflow, wait_s=0):
        return poll(bench,workflow,wait_s)
    polling = obj(dict(workflow=dict(type='string',pattern='^[a-f0-9]{24}$')))
    polling['properties']['wait_s'] = dict(type='number',minimum=0,maximum=30)
    return [Tool('run_case_workflow','Launch verified case commands as a dependency graph. Independent nodes run together; '
                 + ('identical submissions return their original jobs. Give attempt_id for an intentional independent run. Dependent commands get hashed declared outputs.' if attempt_keys else
                    'dependent commands get declared, hashed result files from successful nodes.') + ' Use normal stage tools for physical and visual proof.',
                 run_case_workflow,schema,dict(type='object')),
            Tool('poll_case_workflow','Read a saved workflow handle and each node job, including blocked dependencies. '
                 'Use wait_s to await a dependency without repeated requests. Use regular case tools to read a node.',
                 poll_case_workflow,polling,dict(type='object'))]
