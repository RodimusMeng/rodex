"""Case-local command and inspection tools with explicit input snapshots."""
import ast
from functools import lru_cache
from pathlib import Path
import difflib
import hashlib
from itertools import islice
import json
import os
import re
import signal
import shutil
import tempfile
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

from .observe import obj
from .program import Tool, ToolFeedbackError, current_program_deadline
from .prelude_delivery import bind
from agent_retarget.common import atomic_text, dump

WORD=dict(type='string',minLength=1,maxLength=120)
NAME=re.compile(r'^[a-zA-Z0-9._-]{1,120}$')
IMAGE_INPUT_FIELDS=('kind','event_id','phase_id','frame_index','original_frame','source_time_s',
                    'registered_source_frame','view_id','camera_ids','reference_version','view_mode','azimuth_deg','elevation_deg',
                    'state_basis','origin_job','origin_result_sha256')


def file_hash(path):
    from .perception import digest
    return digest(path)


def relative_path(root, name):
    path=Path(name)
    if path.is_absolute() or not path.parts or any(not NAME.fullmatch(part) or part in ('.','..') for part in path.parts):
        raise ValueError('Choose a relative file inside this case workspace')
    target=(root/path).resolve()
    if not target.is_relative_to(root.resolve()) or target==root.resolve():
        raise ValueError('Choose a relative file inside this case workspace')
    return target


def runner(arguments, work, inputs, scripts, artifacts, source):
    bwrap = sandbox_executable()
    runtime=Path(sys.prefix)
    command=[str(bwrap),'--die-with-parent','--unshare-user','--uid','0','--gid','0',
             '--unshare-pid','--unshare-net','--clearenv','--dev','/dev','--bind',str(artifacts.parent/'scratch'),'/tmp']
    for path in ('/usr','/bin','/lib','/lib64','/etc/ld.so.cache','/etc/localtime','/etc/alternatives'):
        command += ['--ro-bind-try',path,path]
    if runtime.is_dir() and not str(runtime).startswith('/usr'):
        command += ['--ro-bind',str(runtime),str(runtime)]
    library=source/'library'
    command += ['--ro-bind',str(source/'src'),'/project/src']
    if library.is_dir():
        command += ['--ro-bind',str(library),'/project/library']
    pythonpath='/project/src:/code:/work'
    if (library/'dexagent/tool_library').is_dir():
        pythonpath+=':/project/library/dexagent'
    command += ['--ro-bind',str(inputs),'/inputs','--ro-bind',str(scripts),'/code',
                '--bind',str(work),'/work','--bind',str(artifacts),'/result','--chdir','/work',
                '--setenv','HOME','/work','--setenv','TMPDIR','/tmp',
                '--setenv','PATH',f'{runtime}/bin:/usr/bin:/bin',
                '--setenv','PYTHONPATH',pythonpath,'--setenv','PYTHONNOUSERSITE','1',
                '--setenv','MUJOCO_GL','disable','--setenv','OMP_NUM_THREADS','1',
                '--setenv','OPENBLAS_NUM_THREADS','1','--']
    return command+arguments


def sandbox_executable():
    explicit = os.environ.get('DEX_RUA_BWRAP')
    profile = os.environ.get('DEX_RUA_CODEX_PROFILE')
    options = [Path(explicit)] if explicit else [
        *([Path(profile)/'bin/bwrap'] if profile else []), Path('/usr/bin/bwrap'), Path('/bin/bwrap')]
    for path in options:
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    raise ValueError('Set DEX_RUA_BWRAP to the installed host bwrap executable or restore the case sandbox installation.')


def worker(folder):
    request=json.loads((folder/'REQUEST.json').read_text())
    start=time.monotonic()
    exit_code=None
    status='infrastructure_error'
    problem=None
    try:
        scratch=folder/'scratch'
        scratch.mkdir(mode=0o700,exist_ok=True)
        args=runner(request['argv'],Path(request['work']),folder/'inputs',folder/'code',folder/'artifacts',
                    Path(request['source_root']))
        with (folder/'output.log').open('wb') as output:
            proc=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                                  start_new_session=True,env=dict(os.environ))
            try:
                exit_code=proc.wait(timeout=request['timeout_s'])
                status='completed' if exit_code==0 else 'failed'
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
                status='timed_out'
    except (ValueError,OSError) as error:
        problem=type(error).__name__+': '+str(error)
    finally:
        shutil.rmtree(folder/'scratch',ignore_errors=True)
    artifacts = {}
    no_solution=None
    if status == 'completed':
        report=folder/'artifacts'/'no_feasible_solution.json'
        if report.is_file():
            try:
                row=json.loads(report.read_text())
                if (row.get('status')!='no_feasible_solution' or not isinstance(row.get('reason'),str)
                        or not row['reason'].strip() or not isinstance(row.get('counterexample'),(dict,list,str))
                        or not row['counterexample'] or row.get('edits') or len(json.dumps(row))>32000):
                    raise ValueError('Invalid bounded no-feasible-solution report.')
                # A normal mathematical refusal must not coexist with a
                # proposed control packet. Preserve the evidence, not edits.
                control=request.get('control_output')
                if control and relative_path(folder/'artifacts',control).exists():
                    raise ValueError('A no-solution report cannot also declare a control proposal.')
                status='no_feasible_solution'
                no_solution=dict(reason=row['reason'][:500],counterexample=row['counterexample'],
                                 artifact='no_feasible_solution.json')
                artifacts['no_feasible_solution.json']=file_hash(report)
            except (OSError,ValueError,TypeError,AttributeError) as error:
                status,problem='failed',str(error)
    if status == 'completed' and request.get('declared_outputs'):
        for name in request['declared_outputs']:
            try:
                candidate = relative_path(folder/'artifacts',name)
                if not candidate.is_file():
                    raise OSError
                artifacts[name] = file_hash(candidate)
            except (ValueError, OSError):
                status, problem = 'missing_result', f'Command did not produce declared result {name}.'
                break
    result = dict(status=status,exit_code=exit_code,elapsed_s=time.monotonic()-start,error=problem)
    if no_solution:
        result['no_feasible_solution']=dict(reason=no_solution['reason'],artifact=no_solution['artifact'],
            counterexample_preview=json.dumps(no_solution['counterexample'],ensure_ascii=False)[:1200])
    if artifacts:
        result['artifact_sha256'] = artifacts
    dump(folder/'RESULT.json',result)


@lru_cache(maxsize=192)
def archive_fields(path, identity):
    """Read the ZIP directory only. Avoid materializing the trajectory arrays."""
    try:
        with ZipFile(path) as archive:
            return tuple(sorted(name.removesuffix('.npy') for name in archive.namelist()
                                if name.endswith('.npy') and '/' not in name))
    except (OSError, BadZipFile):
        return ()


def _describe_screen(screens):
    """Carry one archived counterexample. A repeated reason never implies identical controls."""
    def key(entry,receipt):
        p=entry.get('control_parent') or {}
        inputs=entry.get('inputs') or {}
        anchor=tuple(p.get(k) for k in ('preflight_id','reference_sha256','model_sha256','reset_sha256'))
        reason=(receipt.get('no_feasible_solution') or {}).get('reason')
        digests=tuple(sorted((k,v.get('sha256')) for k,v in inputs.items()))
        if not reason or not all(anchor) or not entry.get('phase_id') or not digests or not all(v for _,v in digests):return None
        return anchor,entry['phase_id'],digests,reason
    row,entry,receipt=screens[0]
    src=receipt.get('no_feasible_solution') or {}
    reason=src.get('reason')
    if not reason:return
    row['screen_result']=dict(reason=reason[:220],counterexample=(src.get('counterexample_preview') or '')[:340],
        artifact='no_feasible_solution.json')
    group=key(entry,receipt)
    if group:
        prior=[r['job'] for r,e,s in screens[1:] if key(e,s)==group]
        if prior:
            previous=next(e for r,e,_ in screens[1:] if r['job']==prior[0])
            row['screen_result'].update(same_reason_same_inputs=len(prior)+1,prior_job=prior[0],
                argv_changed=entry.get('argv')!=previous.get('argv'),code_changed=entry.get('code')!=previous.get('code'),
                scope='Recent jobs only. Compare actual load and slip before another fit. A screen is local to its tested contacts and constraints.')


class CaseWorkbench:
    def __init__(self, root, provider, evidence, images, *, tool_names=None, resolve_input=None):
        self.root=root/'workbench'
        self.work=self.root/'files'
        self.jobs=self.root/'jobs'
        self.provider=provider
        self.evidence=evidence
        self.images=images
        self.tool_names=tool_names
        self.resolve_input=resolve_input
        # Ephemeral display index. REQUEST/RESULT files remain authoritative, and
        # all actual consumers still read and verify their own original receipts.
        self._recovery_index = None
        self._recovery_stamp = None
        self._recovery_unsealed = set()
        self._prior_recovery_index = {}

    def inputs(self):
        values={}
        for key,value in self.provider().items():
            if value is None:
                continue
            if isinstance(value,dict):
                record = dict(sha256=value['sha256'])
                if 'contact_archive_members' in value:
                    record['contact_archive_members'] = value['contact_archive_members']
                values[key]=(Path(value['path']).resolve(), record)
            else:
                values[key]=(Path(value).resolve(),None)
        for handle,(path,receipt) in self.evidence().items():
            alias='image_'+hashlib.sha256(handle.encode()).hexdigest()[:20]+Path(path).suffix
            if isinstance(receipt, dict):
                witness={key:receipt[key] for key in IMAGE_INPUT_FIELDS if key in receipt}
                record=dict(evidence_handle=handle,sha256=receipt['image_sha256'],observation=witness)
            else:
                record=dict(evidence_handle=handle,sha256=receipt)
            values[alias]=(Path(path).resolve(),record)
        for receipt in (self.root/'mounted_artifacts').glob('*/RECEIPT.json'):
            alias = receipt.parent.name
            if alias not in values:
                record = json.loads(receipt.read_text())
                values[alias] = (receipt.parent/'data', record)
        return {key:(path,evidence) for key,(path,evidence) in values.items()
                if NAME.fullmatch(key) and path.is_file()}

    def native_mounts(self, inputs):
        """Show available evidence by reference, draft and independently replayed scope."""
        if 'case_replay_selection.json' not in inputs:
            return None
        selection = json.loads(inputs['case_replay_selection.json'][0].read_bytes())
        stable = ('compiled_model.mjb','compiled_reference.npz','parent_compiled_reference.npz',
                  'compiled_INITIALIZATION.npz','compiled_BINDINGS.json','task_card.json',
                  'original_native_reference.npz','original_native_model.mjb',
                  'source_gt_motion.npz','source_gt_hand_geometry.npz')
        drafts = ('draft_execution.npz','draft_response.npz','draft_protocol.json','draft_EXECUTION.json')
        def mount(name):
            path, seal = inputs[name]
            row = dict(handle=name, mount_path='/inputs/'+name)
            if seal:
                row['sha256'] = seal['sha256']
            if name.endswith('.npz'):
                stat = path.stat()
                fields = archive_fields(path, (stat.st_dev, stat.st_ino, stat.st_size,
                                               stat.st_mtime_ns, stat.st_ctime_ns))
                row['array_keys'] = list(fields)
            return row
        actual = {}
        for key, row in selection['actual_replay_roles'].items():
            model = row['archive'].removesuffix('execution.npz') + 'model.mjb'
            handles = (model, row['archive'], row['receipt'])
            prefix = row['archive'].removesuffix('execution.npz')
            protocol = prefix + 'protocol.json'
            actual[key] = dict(reference_version=row['reference_version'], preflight_id=row['trial_id'],
                               model_sha256=row.get('model_sha256'), execution_sha256=row.get('execution_sha256'),
                               inputs=[mount(name) for name in (*handles, protocol) if name in inputs])
        historical = selection.get('retained_draft')
        if historical:
            historical = dict(historical, inputs=[mount(name) for name in historical['handles'] if name in inputs])
        return dict(reference=[mount(name) for name in stable if name in inputs],
                    draft=[mount(name) for name in drafts if name in inputs], actual=actual,
                    retained_draft=historical,
                    current_preflight=selection['current_preflight'],
                    current_reference_version=selection['current_reference_version'])

    def inventory(self):
        inputs=self.inputs()
        measurements = []
        for key, (path, evidence) in inputs.items():
            row = dict(handle=key, mount_path='/inputs/'+key, bytes=path.stat().st_size)
            if evidence is None:
                row['sha256'] = file_hash(path)
            else:
                row.update({name: value for name, value in evidence.items()
                            if name != 'contact_archive_members'})
                if members := evidence.get('contact_archive_members'):
                    row['contact_archive'] = dict(format='dex.contact-arrow.v1',
                        signed_members=len(members), members_mounted_with_manifest=True,
                        reader='agent_retarget.retarget.contact_ipc.indexed_session')
            if key in ('INITIALIZATION.npz','compiled_INITIALIZATION.npz'):
                row['state_layout'] = (
                    "from agent_retarget.rua.native_initial_boundary import load_compiled_state, equality_evidence; "
                    f"data = load_compiled_state(model, '/inputs/{key}', 'episode_initial_state'); "
                    "print(equality_evidence(model, data)). Use the displayed mount_path of the paired model. Repeat with "
                    "source_initial_state or settled_state for those snapshots. Complete integration state "
                    "includes time, velocities, controls, equality activation and solver warm-start.")
            measurements.append(row)
        native = self.native_mounts(inputs)
        if native is not None and self.tool_names is not None and 'run_case_skill' in self.tool_names():
            native['available_methods'] = [
                method for scope in ('current', 'retained')
                for method in (self.draft_grip(scope, inputs=inputs), self.draft_response(scope, inputs))
                if method is not None
            ]
            native['method_catalog'] = 'read_operation_method'
        return dict(inputs=measurements,
                    **(dict(native_mounts=native) if native is not None else {}),
                    scripts='/work (editable) and /code (exact submitted snapshots)',
                    output='/result (unique to each command)',
                    home='/work',
                    recent_jobs=[row['job'] for row in self.recovery_jobs()],
                    files=[str(p.relative_to(self.work)) for p in sorted(self.work.rglob('*'))
                           if p.is_file() and not p.is_symlink()][:60],
                    method='read_case_workbench_method',
                    operation_tools=self.operation_tools(),
                    runtime='Python/NumPy/MuJoCo and the currently bound project source',
                    tools='Write or run case-local commands, then review resulting artifacts and submit any changes through the stage tools.')

    def write(self, path, text):
        if path.startswith('/code/'):
            raise ToolFeedbackError('The /code mount is a read-only snapshot. Write a relative name, e.g. solve.py, and pass code_files=["solve.py"] to run /code/solve.py. For published code pass its workbench:ID directly.')
        try:
            target=relative_path(self.work,path)
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        target.parent.mkdir(parents=True,exist_ok=True)
        atomic_text(target,text)
        result=bind(target)
        return dict(path=path,sha256=result['sha256'],bytes=target.stat().st_size)

    def search(self, text, *, in_path=None, max_matches=30):
        """Find case-authored code and notes without paging through prior model prompts."""
        root = relative_path(self.work, in_path) if in_path else self.work
        if in_path and not root.exists():
            raise ToolFeedbackError('Choose an existing file or directory from the case workspace.')
        files = (root,) if root.is_file() else sorted(root.rglob('*'))
        matches = []
        for path in files:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 256_000:
                continue
            try:
                contents = path.read_text()
            except UnicodeError:
                continue
            for number, line in enumerate(contents.splitlines(), 1):
                if (column := line.find(text)) < 0:
                    continue
                if len(matches) == max_matches:
                    return dict(matches=matches, truncated=True)
                matches.append(dict(path=str(path.relative_to(self.work)), line=number,
                                    column=column + 1, text=line[max(0, column-80):column+240]))
        return dict(matches=matches, truncated=False)

    def edit(self, path, expected_sha256, old_text, new_text):
        """Revise the exact version of a case-authored file using one witnessed text match."""
        target = relative_path(self.work, path)
        if not target.is_file():
            raise ToolFeedbackError('Use write_case_file for a new file. Edit an existing case script by its exact relative path.')
        original = target.read_bytes()
        if hashlib.sha256(original).hexdigest() != expected_sha256:
            raise ToolFeedbackError('This case file changed. Reopen it using read_case_file before editing.')
        content = original.decode()
        if content.count(old_text) != 1:
            raise ToolFeedbackError('The selected text must match exactly once. Search or read the file and include more context.')
        return self.write(path, content.replace(old_text, new_text, 1))

    def read_file(self, path, start_line=1, lines=80, job=None, start_column=0, expected_sha256=None):
        bound = None
        if path.startswith('/job/argv/'):
            if not job or not re.fullmatch(r'/job/argv/[0-9]{1,3}', path):
                raise ToolFeedbackError('Choose an exact non-executable argv slot and job handle.')
            request_path = self.job(job)/'REQUEST.json'
            raw = request_path.read_bytes()
            request = json.loads(raw)
            slot = int(path.rsplit('/',1)[1])
            if not 0 < slot < len(request['argv']):
                raise ToolFeedbackError('Choose an existing non-executable argument position.')
            source = request['argv'][slot]
            signature = hashlib.sha256(source.encode()).hexdigest()
            if expected_sha256 is not None and signature != expected_sha256:
                raise ToolFeedbackError('The submitted argument differs from its receipt.')
            from io import StringIO
            chunks, remaining = [], 22000
            next_line = next_column = None
            for index, value in enumerate(islice(StringIO(source), start_line-1, start_line+lines)):
                line = start_line + index
                column = start_column if index == 0 else 0
                if column > len(value):
                    raise ToolFeedbackError('Use the line and column returned by the preceding page')
                if index == lines or remaining == 0:
                    next_line, next_column = line, column
                    break
                value = value[column:]
                chunks.append(value[:remaining])
                if len(value) > remaining:
                    next_line, next_column = line, column+remaining
                    break
                remaining -= len(value)
            if request_path.read_bytes() != raw:
                raise ToolFeedbackError('The submitted request changed while reading.')
            return dict(path=path, sha256=signature, start_line=start_line, start_column=start_column,
                        text=''.join(chunks), next_line=next_line, next_column=next_column,
                        next_page=(dict(path=path,start_line=next_line,start_column=next_column,
                                        lines=lines,job=job) if next_line is not None else None))
        # The inventory exposes an exact handle and a mount path. Both are
        # accepted for immutable text, without guessing or shadowing local code.
        if job is None and NAME.fullmatch(path) and not (self.work/path).is_file():
            if path in self.inputs() or (self.resolve_input and self.resolve_input(path)):
                path='/inputs/'+path
        if path == '/job/output.log':
            if not job:
                raise ToolFeedbackError('Pass the workbench job handle to page its command output.')
            target = self.job(job)/'output.log'
        elif path.startswith('/inputs/'):
            if job:
                raise ToolFeedbackError('Use a result filename with job, or an input mount_path without job.')
            handle = path.removeprefix('/inputs/')
            target, binding = self.inputs().get(handle, (None, None))
            if target is None and self.resolve_input:
                resolved = self.resolve_input(handle)
                if resolved:
                    target, binding = Path(resolved['path']), resolved
            if target is None:
                near = difflib.get_close_matches(handle, self.inputs(), n=3)
                raise ToolFeedbackError(f'Input {handle!r} is absent. Matching registered handles: {near}. '
                                        'For read_case_file prepend the workbench input mount prefix to the exact handle. '
                                        'Use inspect_case_workspace to choose the intended version.')
            suffix = target.suffix.lower() or Path(handle).suffix.lower()
            if suffix not in {'.py','.json','.jsonl','.md','.txt','.csv','.tsv','.toml','.yaml','.yml'} or (binding or {}).get('evidence_handle'):
                raise ToolFeedbackError('Use a scoped command for binary input or observe the image through its evidence handle.')
            bound = (binding or {}).get('sha256')
        elif path.startswith('workbench:'):
            if job:
                raise ToolFeedbackError('Use a published workbench: ID with its script path, or a job and /code/ path, not both.')
            from .workbench_learning import published_code
            scripts,digests=published_code(path, require_script=True)
            name=next(iter(scripts))
            target,bound=scripts[name],digests[name]
        elif path.startswith('/code/'):
            if not job:
                raise ToolFeedbackError('Supply the job handle to read its submitted source snapshot.')
            name = path.removeprefix('/code/')
            request,scripts = self.submitted_command_code(job)
            if name not in scripts:
                raise ToolFeedbackError('Use a source filename from the command receipt.')
            target = scripts[name]
            bound = request['code'][name]['sha256']
        elif path.startswith(('/result/', '/job/')):
            # A mount path is not a host filename. Resolve only an output sealed by this job.
            if not job:
                raise ToolFeedbackError('Pass the producing job with its sealed result path.')
            name = path.split('/', 2)[2]
            folder = self.job(job)
            receipt = {}
            if self.job_status(folder, receipt=receipt) != 'completed':
                raise ToolFeedbackError('This job has no completed result. Check its status or /job/output.log.')
            artifacts = receipt.get('artifact_sha256', {})
            # Older scripts used the producing sandbox output path. Prefer an
            # exact artifact name and accept that spelling only for a sealed file.
            if (name not in artifacts and path.startswith('/job/output/')
                    and name.removeprefix('output/') in artifacts):
                name = name.removeprefix('output/')
            bound = artifacts.get(name)
            if not isinstance(bound, str) or not re.fullmatch('[0-9a-f]{64}', bound):
                raise ToolFeedbackError('Choose an exact sealed_artifacts path on the same job. Use /job/output.log for stdout.')
            target = relative_path(folder/'artifacts', name)
        elif path.startswith('case_inputs/'):
            raise ToolFeedbackError('Use the exact mount_path field from inspect_case_workspace to read a declared text input.')
        else:
            folder=self.job(job)/'artifacts' if job else self.work
            target=relative_path(folder,path)
        if not target.is_file():
            raise ToolFeedbackError('Choose an existing file in this case or command result')
        chunks = []
        remaining = 22000
        next_line = next_column = None
        with target.open('rb') as raw:
            from io import TextIOWrapper
            def identity(stat):
                return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            opened = identity(os.fstat(raw.fileno()))
            signature = file_hash(target)
            if identity(target.stat()) != opened:
                raise ToolFeedbackError('The text artifact changed before reading. Inspect and reopen it.')
            if any(value is not None and value != signature for value in (bound, expected_sha256)):
                raise ToolFeedbackError('The text artifact differs from its receipt. Inspect its current input version.')
            raw.seek(0)
            stream = TextIOWrapper(raw, encoding='utf-8', errors='replace')
            for index, text in enumerate(islice(stream, start_line-1, start_line+lines)):
                line = start_line + index
                column = start_column if index == 0 else 0
                if column > len(text):
                    raise ToolFeedbackError('Use the line and column returned by the preceding page')
                if index == lines or remaining == 0:
                    next_line, next_column = line, column
                    break
                text = text[column:]
                chunks.append(text[:remaining])
                if len(text) > remaining:
                    next_line, next_column = line, column + remaining
                    break
                remaining -= len(text)
            # Match the open descriptor and the current name. The shared digest
            # cache rehashes just-written files, including same-tick overwrites.
            if (identity(os.fstat(raw.fileno())) != opened or identity(target.stat()) != opened
                    or ((bound or expected_sha256) and file_hash(target) != signature)):
                raise ToolFeedbackError('The text artifact changed while reading. Inspect and reopen it.')
        return dict(path=path, sha256=signature, start_line=start_line, start_column=start_column, text=''.join(chunks),
                    next_line=next_line, next_column=next_column,
                    next_page=(dict(path=path,start_line=next_line,start_column=next_column,lines=lines,job=job) if next_line is not None else None))

    def prior_workbenches(self):
        index = self.root/'PREDECESSORS.json'
        return [Path(row['session'])/'workbench' for row in json.loads(index.read_bytes())] if index.is_file() else []

    def job(self, handle):
        if not re.fullmatch('[a-f0-9]{24}',handle):
            raise ToolFeedbackError('Use the handle returned by run_case_command')
        folder=self.jobs/handle
        if (folder/'REQUEST.json').is_file():
            return folder
        for prior in self.prior_workbenches():
            retained = prior/'jobs'/handle
            if (retained/'REQUEST.json').is_file() and (retained/'RESULT.json').is_file():
                return retained
        raise ToolFeedbackError('Unknown case command handle')

    def job_status(self, folder, *, receipt=None):
        result = folder / 'RESULT.json'
        if result.is_file():
            data=json.loads(result.read_text())
            if receipt is not None: receipt.update(data)
            return data['status']
        receipt = folder / 'WORKER.json'
        if not receipt.is_file():
            return 'launch_interrupted'
        pid = json.loads(receipt.read_text())['pid']
        try:
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except FileNotFoundError:
            argv = []
        return 'running' if argv and argv[-1] == os.fsencode(folder) else 'worker_exited'

    def mount_artifact(self, job, path, expected_sha256=None, sha256=None):
        """Mount an existing same-role result in later jobs without serializing its contents."""
        if sha256 is not None:
            if expected_sha256 is not None and expected_sha256!=sha256:raise ToolFeedbackError('Conflicting artifact digests.')
            expected_sha256=sha256
        folder = self.job(job)
        status=self.job_status(folder)
        if status != 'completed' and not(status=='no_feasible_solution' and path=='no_feasible_solution.json'):
            raise ToolFeedbackError('Use a successful completed command or its explicit sealed no-feasible diagnostic from this case and role.')
        try:
            artifact = relative_path(folder/'artifacts', path)
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        if not artifact.is_file():
            raise ToolFeedbackError('Use an existing file from the completed job artifact list.')
        path = Path(path).as_posix()
        result_path = folder/'RESULT.json'
        result = json.loads(result_path.read_text())
        recorded = result.get('artifact_sha256', {}).get(path)
        if status=='no_feasible_solution' and not recorded:
            raise ToolFeedbackError('Use the sealed no-feasible-solution diagnostic, not an unsealed output.')
        signature = file_hash(artifact)
        if (recorded is not None and signature != recorded
                or expected_sha256 is not None and signature != expected_sha256):
            raise ToolFeedbackError('The artifact differs from its sealed digest. Reopen the original result.')
        identity = hashlib.sha256(f'{job}\0{path}\0{signature}'.encode()).hexdigest()
        alias = f'job_artifact_{identity[:32]}'
        mounts = self.root/'mounted_artifacts'
        mounts.mkdir(parents=True, exist_ok=True)
        mount = mounts/alias
        if not mount.is_dir():
            with tempfile.TemporaryDirectory(dir=mounts) as pending:
                staged = Path(pending)
                record = self.snapshot(artifact, staged/'data', expected=signature)
                record.update(origin_job=job, origin_artifact=path,
                              origin_request_sha256=file_hash(folder/'REQUEST.json'),
                              origin_result_sha256=file_hash(result_path))
                dump(staged/'RECEIPT.json', record)
                try:
                    staged.rename(mount)
                except OSError:
                    if not (mount/'RECEIPT.json').is_file():
                        raise
        record = json.loads((mount/'RECEIPT.json').read_text())
        if record['sha256'] != signature or file_hash(mount/'data') != signature:
            raise ToolFeedbackError('The retained artifact mount changed. Inspect the case workspace.')
        return dict(handle=alias, mount_path='/inputs/'+alias, **record)

    def _job_directory_stamp(self, directory=None):
        try:
            st=(self.jobs if directory is None else directory).stat()
            return (st.st_dev,st.st_ino,st.st_mtime_ns,st.st_ctime_ns)
        except FileNotFoundError:
            return None

    def _refresh_recovery_job(self, request, *, receipt=None):
        row=self._recovery_index[request]
        status=self.job_status(request.parent,receipt=receipt)
        row['status']=status
        # A missing RESULT (including worker_exited or launch_interrupted) is
        # never an immutable terminal result; it must still be rechecked.
        if (request.parent/'RESULT.json').is_file():
            self._recovery_unsealed.discard(request)
        else:
            self._recovery_unsealed.add(request)
        return status

    def _remember_launched_job(self, request, before):
        if self._recovery_index is None or self._recovery_stamp != before:
            self._recovery_index = None
            return
        self._recovery_index[request]=dict(mtime=request.stat().st_mtime,status='running')
        self._recovery_unsealed.add(request)
        self._recovery_stamp=self._job_directory_stamp()

    @staticmethod
    def _source_slot(entry, job):
        argv=entry.get('argv',())
        if len(argv)>2 and argv[1]=='-c':
            return dict(job=job,path='/job/argv/2',argument='2')
        return None

    def recovery_jobs(self):
        """Present recent original jobs without rereading every sealed RESULT."""
        stamp=self._job_directory_stamp()
        if self._recovery_index is None or self._recovery_stamp != stamp:
            self._recovery_index={p:dict(mtime=p.stat().st_mtime,status=None)
                                  for p in self.jobs.glob('*/REQUEST.json')}
            self._recovery_unsealed=set(self._recovery_index)
            self._recovery_stamp=stamp
        # Only nonterminal jobs need to be refreshed each round.
        for request in tuple(self._recovery_unsealed):
            self._refresh_recovery_job(request)
        ordered=sorted(self._recovery_index,key=lambda p:self._recovery_index[p]['mtime'],reverse=True)
        pending, recent = [], []
        screens=[]
        for request in ordered:
            status=self._recovery_index[request]['status']
            rows=pending if status=='running' else recent
            if len(rows)<6:
                # Recheck the visible entries and read their original requests.
                receipt={}
                status=self._refresh_recovery_job(request,receipt=receipt)
                rows=pending if status=='running' else recent
                if len(rows)<6:
                    entry=json.loads(request.read_text())
                    job=request.parent.name
                    row=dict(job=job,status=status,phase_id=entry.get('phase_id'),
                             reason=entry['reason'],request_sha256=file_hash(request))
                    if status!='running':
                        row['reuse_job']=job
                        if slot:=self._source_slot(entry,job):row['editable_source']=slot
                        if len(recent)<3:
                            if entry.get('control_parent'):row['control_parent']=entry['control_parent']
                            if entry.get('declared_outputs'):row['declared_outputs']=entry['declared_outputs']
                            argv_text=json.dumps(entry['argv'],ensure_ascii=False)
                            if len(argv_text.encode())<=1000 and not re.search(r'(?<![\w])/(?:mnt|Users|home|tmp)/',argv_text):row['argv']=entry['argv']
                            if entry.get('code'):row['code_files']=list(entry['code'])
                    if status=='no_feasible_solution':
                        screens.append((row,entry,receipt))
                    if status=='missing_result' and len(recent)==0:
                        row['output_error']=str(receipt.get('error') or '')[:180]
                    rows.append(row)
            if len(pending)==len(recent)==6:break
        if screens and recent and screens[0][0] is recent[0]:
            _describe_screen(screens)
        retained = []
        predecessors=self.prior_workbenches()
        self._prior_recovery_index={p:v for p,v in self._prior_recovery_index.items() if p in predecessors}
        for prior in predecessors:
            directory=prior/'jobs'
            stamp=self._job_directory_stamp(directory)
            saved=self._prior_recovery_index.get(prior)
            if saved is None or saved['stamp']!=stamp:
                ordered=sorted(directory.glob('*/REQUEST.json'), key=lambda p:p.stat().st_mtime, reverse=True)
                saved=dict(stamp=stamp,ordered=ordered,
                           unfinished={p for p in ordered if not (p.parent/'RESULT.json').is_file()})
                self._prior_recovery_index[prior]=saved
            else:
                for request in tuple(saved['unfinished']):
                    if (request.parent/'RESULT.json').is_file():saved['unfinished'].discard(request)
            count=0
            for request in saved['ordered']:
                if request in saved['unfinished']:continue
                if not (request.parent/'RESULT.json').is_file():
                    saved['unfinished'].add(request);continue
                entry=json.loads(request.read_text())
                retained.append(dict(job=request.parent.name,status=self.job_status(request.parent),
                                     reason=entry['reason'],retained_from=prior.parent.parents[1].name))
                count+=1
                if count==3:break
        return pending + recent + retained

    def bind_control_inputs(self, input_handles, control_reference=None, *, available=None):
        available=self.inputs() if available is None else available
        handles=[name.removeprefix('/inputs/') for name in input_handles]
        # Only explicit control reference handles choose the parent. A pose,
        # result or force archive is evidence and never selects a control parent.
        explicit=[name for name in handles if name in ('compiled_reference.npz','parent_compiled_reference.npz')
                  or re.fullmatch(r'(?:probe_[0-9a-f]{20}_[0-9a-f]{64}|preflight_[0-9a-f]{64})_reference[.]npz',name)]
        if control_reference is not None:
            control_reference=control_reference.removeprefix('/inputs/')
            if re.fullmatch(r'[0-9a-f]{64}',control_reference):
                control_reference='preflight_'+control_reference+'_reference.npz'
        if control_reference is None:
            if len(explicit)==1:control_reference=explicit[0]
            elif len(explicit)>1:
                # Several probes may refer to the exact same control parent.
                # Compare physical bytes, not the number of evidence names.
                def identity(name):
                    prefix=name.removesuffix('reference.npz')
                    roles=(name,'compiled_model.mjb','compiled_INITIALIZATION.npz') if name in ('compiled_reference.npz','parent_compiled_reference.npz') else (name,prefix+'model.mjb',prefix+'INITIALIZATION.npz')
                    values=[]
                    for h in roles:
                        row=available.get(h)
                        if row is None and self.resolve_input:
                            got=self.resolve_input(h)
                            if got:row=(Path(got['path']),{'sha256':got['sha256']});available[h]=row
                        values.append((row[1]['sha256'] if row[1] else file_hash(row[0])) if row else None)
                    return tuple(values)
                choices={identity(h) for h in explicit}
                if len(choices)!=1 or any(v is None for v in next(iter(choices))):
                    raise ToolFeedbackError('Select one exact control_reference; the mounted references have different or unproven physical parents.')
                control_reference=explicit[0]
            else:control_reference='compiled_reference.npz'
        if control_reference in ('compiled_reference.npz','parent_compiled_reference.npz'):
            model='compiled_model.mjb'
            optional=('compiled_INITIALIZATION.npz',)
        elif re.fullmatch(r'(?:probe_[0-9a-f]{20}_[0-9a-f]{64}|preflight_[0-9a-f]{64})_reference[.]npz',control_reference):
            prefix=control_reference.removesuffix('reference.npz')
            model=prefix+'model.mjb'
            optional=(prefix+'INITIALIZATION.npz',prefix+'BINDINGS.json')
        else:raise ToolFeedbackError('Choose the current or exact retained probe reference.')
        required=(model,control_reference,'task_card.json')
        if control_reference=='parent_compiled_reference.npz' and control_reference not in available and 'case_replay_selection.json' in available:
            selection=json.loads(available['case_replay_selection.json'][0].read_bytes())
            if selection['selected_parent_version']==selection['current_reference_version'] and 'compiled_reference.npz' in available:
                available[control_reference]=available['compiled_reference.npz']
        for name in (*required,*optional):
            if name not in available and self.resolve_input:
                row=self.resolve_input(name)
                if row:available[name]=(Path(row['path']),{'sha256':row['sha256']})
        if not all(name in available for name in required):
            raise ToolFeedbackError('The selected physical model/reference/task binding is unavailable before computation.')
        selected=dict(reference_handle=control_reference,model_handle=model,
                      reference_sha256=available[control_reference][1]['sha256'] if available[control_reference][1] else file_hash(available[control_reference][0]),
                      model_sha256=available[model][1]['sha256'] if available[model][1] else file_hash(available[model][0]))
        if control_reference.startswith('probe_'):
            selected['probe_id']=control_reference.split('_')[2]
            selected['preflight_prefix']=control_reference.split('_')[1]
            if self.resolve_input:
                resolved=self.resolve_input(control_reference)
                if resolved and resolved['sha256']==selected['reference_sha256']:
                    selected['preflight_id']=resolved.get('preflight_id')
        elif control_reference.startswith('preflight_'):
            got=self.resolve_input(control_reference) if self.resolve_input else None
            selected['preflight_id']=(got or {}).get('preflight_id',control_reference.split('_')[1])
        elif 'case_replay_selection.json' in available:
            selection=json.loads(available['case_replay_selection.json'][0].read_bytes())
            selected['preflight_id']=selection.get('current_preflight') if control_reference=='compiled_reference.npz' else None
        reset=next((h for h in optional if h.endswith('INITIALIZATION.npz') and h in available),None)
        if reset:selected['reset_sha256']=available[reset][1]['sha256'] if available[reset][1] else file_hash(available[reset][0])
        return list(dict.fromkeys([*handles,*required,*(h for h in optional if h in available)])),selected

    def available_script_inputs(self, argv, scripts, *, available=None):
        if available is None:available=self.inputs()
        return self.script_input_names(argv,scripts)&set(available)

    def _continued_draft_comparison(self, request, handles, reference, *, inputs=None):
        """Keep an exact Job replay and move just its draft operand to the selected candidate."""
        fixed = ('compiled_model.mjb','original_native_reference.npz')
        actual,draft = 'actual_execution.npz','draft_execution.npz'
        needed = {*fixed,actual,draft}
        if (set(handles) != needed or not needed <= request['inputs'].keys()
                or set(request['argv'][3:]) != {'/inputs/'+name for name in needed}
                or len(request['argv']) != 7 or request['argv'][:2] != ['python','-c']
                or request.get('control_parent') or request.get('control_output')
                or request.get('declared_outputs') or not self.resolve_input):
            return None
        current=(inputs or self.inputs)()
        if not {'case_replay_selection.json','task_card.json',draft,*fixed} <= current.keys() or actual in current:
            return None
        if any(name not in request['inputs']
               or file_hash(current[name][0]) != request['inputs'][name]['sha256']
               for name in (*fixed,'task_card.json')):
            return None
        ident=Path(current[draft][0]).parent.name
        selected=current['case_replay_selection.json'][0]
        preflight=json.loads(selected.read_bytes())['current_preflight']
        if reference != preflight or not re.fullmatch(r'[a-f0-9]{64}',ident):
            return None
        addressed=f'draft_{ident}_execution.npz'
        row=self.resolve_input(addressed)
        if row is None or Path(row['path']) != current[draft][0]:
            return None
        return {draft:addressed}

    def run(self, argv=None, input_handles=None, code_files=None, timeout_s=None, reason='', wait_s=0, phase_id=None,
            expected_input_digests=None, declared_outputs=None, control_output=None, control_reference=None,
            reuse_job=None,argv_updates=None,input_updates=None):
        # Resolve the currently bound catalog at most once per command.
        # Parent selection and snapshot digests are still checked at launch.
        catalog=None
        def current_inputs():
            nonlocal catalog
            if catalog is None:
                catalog=self.inputs()
            return catalog
        retained={}
        scripts={}
        expected_code_digests={}
        shared_code={}
        retained_parent=None
        outputs_explicit=declared_outputs is not None
        if not outputs_explicit:declared_outputs=()
        measurement_only=False
        if input_updates:
            if reuse_job is None or argv is not None:
                raise ToolFeedbackError('Use input_updates with the retained job argv.')
        if reuse_job is not None:
            folder=self.job(reuse_job)
            request=json.loads((folder/'REQUEST.json').read_bytes())
            if self.job_status(folder)=='running':
                raise ToolFeedbackError('This job is still running; poll it before starting a new calculation.')
            if (input_handles is not None and control_reference and argv is None and not any((
                    argv_updates,input_updates,code_files,control_output,outputs_explicit,expected_input_digests))):
                if replacement := self._continued_draft_comparison(request,input_handles,control_reference,inputs=current_inputs):
                    # Observation inputs retain their requested roles. The exact
                    # preflight was verified above, so no control output binding.
                    input_handles,control_reference,input_updates=None,None,replacement
            if argv_updates:
                if argv is not None:
                    raise ToolFeedbackError('Use argv_updates on the retained invocation or supply replacement argv, not both.')
                argv=list(request['argv'])
                for key,value in argv_updates.items():
                    if key.isdigit():
                        i=int(key)
                    else:
                        matches=[i+1 for i,arg in enumerate(argv) if arg==key]
                        if len(matches)!=1:raise ToolFeedbackError('Choose one exact existing argument flag or its numeric position.')
                        i=matches[0]
                    if not 0<i<len(argv):
                        hint = ' Inline Python is argv_updates key "2".' if self._source_slot(request, reuse_job) else ''
                        raise ToolFeedbackError('Choose an existing non-executable argument position.'+hint)
                    if isinstance(value,str):
                        argv[i]=value
                    elif isinstance(value,dict) and set(value)=={'replace'} and isinstance(value['replace'],list) and 0<len(value['replace'])<=16:
                        source=argv[i]
                        for index,patch in enumerate(value['replace']):
                            if (not isinstance(patch,dict) or set(patch)!={'old','new'}
                                    or not isinstance(patch['old'],str) or not patch['old']
                                    or not isinstance(patch['new'],str)):
                                raise ToolFeedbackError('Use nonempty old text and its new string for each replacement.')
                            old=patch['old']
                            count=source.count(old)
                            if count!=1:
                                # Show the owner a spelling hint only. Never apply a fuzzy patch.
                                hint=''
                                if count==0 and i==2 and argv[1]=='-c' and len(old)<=120:
                                    needle=''.join(old.split())
                                    flat=''.join(source.split())
                                    if needle and flat.count(needle)==1:
                                        at=flat.index(needle)
                                        offsets=[m.start() for m in re.finditer(r'\S',source)]
                                        exact=source[offsets[at]:offsets[at+len(needle)-1]+1]
                                        if len(exact)<=140 and source.count(exact)==1:
                                            hint=f' Whitespace variant in script: {exact!r}.'
                                raise ToolFeedbackError(
                                    f'argv_updates[{key!r}].replace[{index}] matched {count} times. '
                                    f'Use one exact match. Job {reuse_job}, /job/argv/{i}.{hint}')
                            source=source.replace(patch['old'],patch['new'],1)
                        argv[i]=source
                    else:raise ToolFeedbackError('Use a string or explicit replace list for an existing argument.')
            if argv is None:argv=list(request['argv'])
            if input_handles is not None and input_updates:
                # Full explicit rebinding reuses only code/argv. Never inherit old
                # compiled aliases, input digests or a parent from an observation.
                if (not control_reference or not self.resolve_input or not isinstance(input_updates,dict)
                        or not all(isinstance(x,str) for x in input_updates.values())
                        or len(set(input_updates.values()))!=len(input_updates)
                        or not set(input_updates.values()).issubset(input_handles)):
                    raise ToolFeedbackError('For new bindings supply the exact control_reference and all new input_handles.')
                for old,new in input_updates.items():
                    if (not all(isinstance(x,str) and re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',x) for x in (old,new))
                            or old not in request['inputs'] or old in input_handles
                            or '/inputs/'+old not in request['argv']
                            or not self.resolve_input(new)
                            or any('/inputs/'+old in x and x!='/inputs/'+old for x in argv)):
                        raise ToolFeedbackError('Only replace complete addressed draft arguments when rebinding a control.')
                    if '/inputs/'+old not in argv and '/inputs/'+new not in argv:
                        raise ToolFeedbackError('Conflicting argv and input updates.')
                    argv=['/inputs/'+new if x=='/inputs/'+old else x for x in argv]
            if input_handles is None:
                input_handles=list(request['inputs'])
                retained={name:(relative_path(folder/'inputs',name),dict(row))
                          for name,row in request['inputs'].items()}
                if input_updates:
                    if (not isinstance(input_updates,dict)
                            or any(not isinstance(k,str) or not NAME.fullmatch(k) or not isinstance(v,str) or not NAME.fullmatch(v)
                                   for k,v in input_updates.items())
                            or len(set(input_updates.values()))!=len(input_updates)):
                        raise ToolFeedbackError('Choose distinct exact old and new input handles.')
                    current=current_inputs()
                    protected={'task_card.json','case_replay_selection.json'}
                    parent=request.get('control_parent') or {}
                    # Partial observation replacement must not reinterpret a
                    # physical parent; changing one uses the explicit old route.
                    protected.update(v for v in (parent.get('reference_handle'),parent.get('model_handle')) if v)
                    if parent:
                        protected.update(n for n in retained if n.endswith(('INITIALIZATION.npz','BINDINGS.json')))
                    for old,new in input_updates.items():
                        if old not in retained or new in retained or old==new:
                            raise ToolFeedbackError('Choose an existing old input and a distinct new registered handle.')
                        if old in protected or retained[old][1].get('contact_archive_member'):
                            raise ToolFeedbackError('This is a parent, source or archive member binding; use explicit new inputs instead.')
                        row=current.get(new)
                        if row is None and self.resolve_input:
                            got=self.resolve_input(new)
                            if got:row=(Path(got['path']),dict(got))
                        if row is None or not row[0].is_file():
                            raise ToolFeedbackError('The replacement input is not registered in this case.')
                        before='/inputs/'+old
                        after='/inputs/'+new
                        if any(before in arg and arg!=before for arg in argv):
                            raise ToolFeedbackError('An embedded input path needs an explicit source edit before replacement.')
                        if before not in argv and after not in argv:
                            raise ToolFeedbackError('Replace an exact argv mount path, or edit the existing argument explicitly.')
                        argv=[after if arg==before else arg for arg in argv]
                        idx=input_handles.index(old);input_handles[idx]=new
                        del retained[old]
                        new_record=dict(row[1] or dict(sha256=file_hash(row[0])))
                        retained[new]=(row[0],new_record)
                        # If a new index requires an already retained identical
                        # immutable shard, stage it from that index only once.
                        for member,member_row in new_record.get('contact_archive_members',{}).items():
                            if member in retained:
                                old_row=retained[member][1]
                                if not old_row.get('contact_archive_member') or old_row['sha256']!=member_row['sha256']:
                                    raise ToolFeedbackError('Conflicting sealed endpoint contact archive members.')
                                del retained[member];input_handles.remove(member)
                expected_input_digests=dict({name:row['sha256'] for name,(_,row) in retained.items()},
                                           **(expected_input_digests or {}))
            if code_files is None:
                scripts={name:relative_path(folder/'code',name) for name in request['code']}
                shared_code=request.get('shared_code',{})
                expected_code_digests={name:row['sha256'] for name,row in request['code'].items()}
                if any(file_hash(path)!=request['code'][name]['sha256'] for name,path in scripts.items()):
                    raise ToolFeedbackError('Retained job code has changed.')
            if phase_id is None:phase_id=request.get('phase_id')
            if timeout_s is None:timeout_s=request['timeout_s']
            # A native job may change purpose (control -> measurement) or rename just
            # its control. Retain unmodified products only when no new list is supplied.
            old_control=request.get('control_output')
            if request.get('control_parent'):
                measurement_only=outputs_explicit and not declared_outputs and control_output is None
                if outputs_explicit:
                    if control_output is None and old_control and old_control in {v.removeprefix('/result/') for v in declared_outputs}:
                        control_output=old_control
                else:
                    declared_outputs=[p for p in request.get('declared_outputs',()) if p!=old_control]
                    if control_output is None:control_output=old_control
            else:
                if not declared_outputs:declared_outputs=request.get('declared_outputs',())
                if control_output is None:control_output=old_control
            if retained and (control_reference is None or input_updates):
                retained_parent=request.get('control_parent')
                if control_reference is None:
                    control_reference=(retained_parent or {}).get('reference_handle')
        if argv_updates and reuse_job is None:
            raise ToolFeedbackError('Use argv_updates only with a retained reuse_job.')
        if argv is not None and input_handles is None and 'case_replay_selection.json' in current_inputs():
            input_handles=[]
        if argv is None or input_handles is None:
            raise ToolFeedbackError('Supply argv and input_handles for a new job, or reuse_job to continue a retained command.')
        for name in code_files or ():
            if name.startswith('workbench:'):
                from .workbench_learning import published_code
                published,digests=published_code(name)
                for code,path in published.items():
                    if code in scripts and scripts[code]!=path:
                        raise ToolFeedbackError('Two different scripts would have the same /code mount; choose one.')
                    scripts[code]=path
                    expected_code_digests[code]=digests[code]
                    shared_code[code]=dict(method=name,sha256=digests[code])
                continue
            path=relative_path(self.work,name)
            if not path.is_file():
                raise ToolFeedbackError(f'{name!r} is not a local file. For shared scripts use code_files=["workbench:ID"] with the published method ID. For a prior command use reuse_job. For new code write the relative filename first.')
            if name in scripts and scripts[name]!=path:
                raise ToolFeedbackError('Two different scripts would have the same /code mount; choose one.')
            scripts[name]=path
        if input_updates and set(input_updates)&self.script_input_names(argv,scripts):
            raise ToolFeedbackError('An existing script still references the old input. Edit that explicit reference or use the retained argv path.')
        if input_updates and retained:
            literal=self.script_input_names(argv,scripts)
            for old,new in input_updates.items():
                pattern=r'probe_[0-9a-f]{20}_[0-9a-f]{64}_result[.]json'
                if not (re.fullmatch(pattern,old) and re.fullmatch(pattern,new)):continue
                prefix=old.removesuffix('result.json')
                parent=request.get('control_parent') or {}
                for suffix in ('model.mjb','poses.npz','BINDINGS.json'):
                    h=prefix+suffix
                    if h in retained and h not in literal and h!=parent.get('model_handle'):
                        retained.pop(h);input_handles.remove(h)
                        if expected_input_digests is not None:expected_input_digests.pop(h,None)
        if shared_code:
            # Mount declared argv paths and deterministic script inputs: do not
            # make the owner repeat known aliases, or silently choose a replay.
            referenced={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
            inferred=self.available_script_inputs(argv,scripts,available=current_inputs()) if not retained else self.script_input_names(argv,scripts)&set(retained)
            input_handles=list(dict.fromkeys([*input_handles,*sorted(referenced | inferred)]))
        # Existing control packet naming is recognized even when the author
        # omitted the optional declaration. Do not interpret arbitrary JSON
        # diagnostic outputs as control proposals.
        if control_output is None and not measurement_only:
            names=[*declared_outputs,*(arg.removeprefix('/result/') for arg in argv if arg.startswith('/result/'))]
            known=list(dict.fromkeys(x for x in names if Path(x).name in ('control_edits.json','edits.json')))
            if len(known)==1 and 'case_replay_selection.json' in current_inputs():control_output=known[0]
        selected=None
        if control_output is not None:
            control_output=control_output.removeprefix('/result/')
            declared_outputs=[x.removeprefix('/result/') for x in declared_outputs]
            relative_path(self.work,control_output)
            if not control_output.endswith('.json'):
                raise ToolFeedbackError('Choose a JSON control proposal output in /result.')
            available=dict(current_inputs(),**retained)
            referenced={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
            inferred=self.available_script_inputs(argv,scripts,available=current_inputs()) if not retained else self.script_input_names(argv,scripts)&set(retained)
            input_handles=list(dict.fromkeys([*input_handles,*sorted(referenced | inferred)]))
            input_handles,selected=self.bind_control_inputs(input_handles,control_reference,available=available)
            if retained_parent:
                if any(retained_parent.get(k) and retained_parent[k]!=selected.get(k)
                       for k in ('reference_sha256','model_sha256','reset_sha256')):
                    raise ToolFeedbackError('The retained control parent bytes differ. Select the intended parent and construct with explicit new inputs.')
                # A live compiled alias can advance after the earlier job.
                # The retained request and snapshots are authoritative for its
                # continued computation, not today’s current preflight label.
                if retained_parent.get('preflight_id'):
                    selected['preflight_id']=retained_parent['preflight_id']
            declared_outputs=list(dict.fromkeys([*declared_outputs,control_output]))
        elif control_reference is not None:
            # A measurement may name its exact reference without exporting control.
            # Use the regular binding and digest verification, no control packet.
            available = dict(current_inputs(), **retained)
            if 'case_replay_selection.json' not in available:
                raise ToolFeedbackError('Use control_reference with a declared control_output.')
            input_handles,selected = self.bind_control_inputs(input_handles, control_reference, available=available)
            if retained_parent and any(retained_parent.get(k) and retained_parent[k]!=selected.get(k)
                                       for k in ('reference_sha256','model_sha256','reset_sha256')):
                raise ToolFeedbackError('The retained control parent bytes differ. Select the intended parent.')
            if 'compiled_reference.npz' in input_handles and selected['reference_handle']!='compiled_reference.npz':
                current = available.get('compiled_reference.npz')
                if not current or file_hash(current[0]) != selected['reference_sha256']:
                    raise ToolFeedbackError('Use the explicit reference handle. The current compiled reference differs.')
        return self.launch(argv,input_handles,scripts,reason,300 if timeout_s is None else timeout_s,wait_s,phase_id,
                           expected_input_digests=expected_input_digests,declared_outputs=declared_outputs,
                           retained_inputs=retained,control_parent=selected,control_output=control_output,
                           reuse_job=reuse_job,expected_code_digests=expected_code_digests,shared_code=shared_code,resolved_inputs=catalog)

    def submitted_command_code(self, job):
        # Submitted source is immutable and useful for diagnostics even if a
        # worker failed. This is deliberately not a successful result receipt.
        folder=self.job(job)
        request=json.loads((folder/'REQUEST.json').read_text())
        scripts={name:relative_path(folder/'code',name) for name in request['code']}
        if any(file_hash(path)!=request['code'][name]['sha256'] for name,path in scripts.items()):
            raise ToolFeedbackError('The submitted code differs from its request digest.')
        return request,scripts

    def reviewed_command(self, job):
        folder=self.job(job)
        result=folder/'RESULT.json'
        if not result.is_file() or json.loads(result.read_text())['status']!='completed':
            raise ToolFeedbackError('Choose a completed command with a successful result for this method')
        request,scripts=self.submitted_command_code(job)
        argv = request['argv']
        inline_python = len(argv) >= 3 and argv[:2] == ['python','-c'] and bool(argv[2].strip())
        if not scripts and not inline_python:
            raise ToolFeedbackError('Bind a successful job with its submitted code or inline Python.')
        return request,scripts,dict(job=job,request_sha256=file_hash(folder/'REQUEST.json'),
                                   result_sha256=file_hash(result),code=request['code'])

    def reuse_method(self, receipt, input_handles, reason, argv=None, phase_id=None, wait_s=0):
        request,scripts,current=self.reviewed_command(receipt['job'])
        if current!=receipt:
            raise ToolFeedbackError('The saved command differs from the method receipt')
        outputs=request.get('declared_outputs',())
        selected=None
        control_output=request.get('control_output') or next((x for x in outputs if Path(x).name=='control_edits.json'),None)
        if control_output:
            input_handles,selected=self.bind_control_inputs(input_handles)
        return self.launch(request['argv'] if argv is None else argv,input_handles,scripts,reason,
                           request['timeout_s'],wait_s,phase_id,declared_outputs=outputs,
                           control_parent=selected,control_output=control_output)

    @staticmethod
    def script_contract(argv, scripts):
        """Discover literal input paths and source-specific bindings without executing a script."""
        python=Path(argv[0]).name
        if not re.fullmatch(r'python(?:[0-9.]+)?',python):
            return dict(inputs=[],source_literals=[],dynamic_inputs=False)
        sources=[path.read_bytes() for path in scripts.values() if path.suffix=='.py']
        if len(argv)>2 and argv[1]=='-c':sources.append(argv[2])
        names=set();specific=set();dynamic=False
        def inspect_string(value):
            nonlocal dynamic
            if value.startswith('/inputs/'):
                name=value.removeprefix('/inputs/')
                if NAME.fullmatch(name):names.add(name)
                elif name and any(c in name for c in '*?{'):dynamic=True
            if re.search(r'(?:O[0-9]{2}@[0-9]+@[0-9]+|mechanism_[0-9]+_[A-Za-z0-9_@]+|obj_[0-9]+_[0-9]+)',value):
                specific.add(value[:160])
        for arg in argv:
            if isinstance(arg,str):inspect_string(arg)
        for source in sources:
            try:tree=ast.parse(source)
            except (SyntaxError,ValueError):
                dynamic=True;continue
            env={}
            def constant(node):
                if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
                if isinstance(node,ast.Name):return env.get(node.id)
                if isinstance(node,ast.Call) and len(node.args)==1 and (isinstance(node.func,ast.Name) and node.func.id in ('Path','str') or isinstance(node.func,ast.Attribute) and node.func.attr=='Path'):
                    return constant(node.args[0])
                if isinstance(node,ast.BinOp):
                    a,b=constant(node.left),constant(node.right)
                    if a is not None and b is not None:
                        if isinstance(node.op,ast.Div):return a.rstrip('/')+'/'+b.lstrip('/')
                        if isinstance(node.op,ast.Add):return a+b
                return None
            for _ in range(3):
                for node in ast.walk(tree):
                    if isinstance(node,(ast.Assign,ast.AnnAssign)):
                        value=constant(node.value) if node.value is not None else None
                        for target in (node.targets if isinstance(node,ast.Assign) else [node.target]):
                            if isinstance(target,ast.Name) and value is not None:env[target.id]=value
            for node in ast.walk(tree):
                value=constant(node)
                if value is not None:inspect_string(value)
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('glob','rglob','iterdir') and (constant(node.func.value) or '').startswith('/inputs'):
                    dynamic=True
                if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Div,ast.Add)) and (constant(node.left) or '').startswith('/inputs') and constant(node.right) is None:
                    dynamic=True
        return dict(inputs=sorted(names),source_literals=sorted(specific),dynamic_inputs=dynamic)

    @staticmethod
    def script_input_names(argv, scripts):
        return set(CaseWorkbench.script_contract(argv,scripts)['inputs'])

    @staticmethod
    def replay_mounts(available, handles, *, script_inputs=()):
        selection = json.loads(available['case_replay_selection.json'][0].read_bytes())
        roles = selection['actual_replay_roles']
        aliases_used = {}

        def mount_alias(alias, canonical):
            if canonical not in available:
                return
            if alias not in available:
                available[alias] = available[canonical]
                aliases_used[alias] = canonical
            if alias not in handles:
                handles.append(alias)
            if canonical not in handles:
                handles.append(canonical)

        parent = roles.get('selected_parent')
        if parent is None and selection['selected_parent_version'] == selection['current_reference_version']:
            parent = roles.get('current')
        if parent:
            aliases = {'parent_execution.npz': parent['archive'],
                       'parent_EXECUTION.json': parent['receipt']}
            if (parent is roles.get('current')
                    and parent['reference_version'] == selection['selected_parent_version']):
                aliases['parent_actual_execution.npz'] = parent['archive']
                aliases['parent_actual_EXECUTION.json'] = parent['receipt']
                aliases['parent_actual_model.mjb'] = 'actual_model.mjb'
            for alias, canonical in aliases.items():
                if alias in handles:
                    mount_alias(alias, canonical)

        # Legacy actual_* names work for the current independent replay or
        # one unambiguous mounted replay. A diagnostic never substitutes for it.
        names = ('actual_model.mjb', 'actual_execution.npz', 'actual_EXECUTION.json', 'actual_protocol.json')
        combined = set(handles) | set(script_inputs)
        chosen = [role for role in roles.values()
                  if any(role['archive'].removesuffix('execution.npz') + name.removeprefix('actual_') in handles
                         for name in names)]
        if not chosen and len(roles) == 1:
            chosen = list(roles.values())
        selected = chosen[0] if len(chosen) == 1 else None
        for name in names:
            if name not in combined:
                continue
            if name in available and name in handles:
                continue
            canonical = (selected['archive'].removesuffix('execution.npz') + name.removeprefix('actual_')
                         if selected else None)
            if name in handles:
                if canonical and name not in available:
                    mount_alias(name, canonical)
                continue
            if canonical is None or canonical not in available:
                continue
            if name in available and available[name][0] != available[canonical][0]:
                continue
            explicitly_paired = any(
                selected['archive'].removesuffix('execution.npz') + suffix in handles
                for suffix in ('model.mjb', 'execution.npz', 'EXECUTION.json', 'protocol.json'))
            same_compiled_model = (name == 'actual_model.mjb' and 'compiled_model.mjb' in handles
                                   and 'compiled_model.mjb' in available
                                   and selected.get('model_sha256') == file_hash(available['compiled_model.mjb'][0]))
            if explicitly_paired or same_compiled_model:
                mount_alias(name, canonical)

        # A script may refer to a sibling of its declared draft. Mount just
        # those exact paths, within the same already-bound candidate.
        draft_files = ('execution.npz', 'response.npz', 'protocol.json', 'EXECUTION.json', 'model.mjb')
        for prefix in ('draft_', 'retained_draft_'):
            siblings = {prefix + suffix for suffix in draft_files}
            if siblings.intersection(handles):
                for name in sorted(siblings.intersection(script_inputs, available) - set(handles)):
                    handles.append(name)
        if ('parent_compiled_reference.npz' in handles
                and 'parent_compiled_reference.npz' not in available
                and selection['selected_parent_version'] == selection['current_reference_version']
                and 'compiled_reference.npz' in available):
            available['parent_compiled_reference.npz'] = available['compiled_reference.npz']
            if 'compiled_reference.npz' not in handles:
                handles.append('compiled_reference.npz')
        for role in roles.values():
            archive, receipt = role['archive'], role['receipt']
            if archive in handles and receipt in available and receipt not in handles:
                handles.append(receipt)
        return aliases_used

    def launch(self, argv, input_handles, scripts, reason, timeout_s, wait_s, phase_id,
               *, expected_input_digests=None, reserved_job=None, work_directory=None, declared_outputs=(),
               retained_inputs=None,control_parent=None,control_output=None,reuse_job=None,
               expected_code_digests=None,shared_code=None,resolved_inputs=None):
        if not reason.strip():
            raise ToolFeedbackError('State the question, calculation or trial this command will address')
        if not argv or not argv[0].strip():
            raise ToolFeedbackError('Specify the executable as the first argument.')
        if any('\0' in arg for arg in argv) or sum(len(arg.encode())+1 for arg in argv) > 128_000:
            raise ToolFeedbackError('Command arguments must be NUL-free and total at most 128000 bytes. '
                                    'Put larger input in a case file and pass its mounted path.')
        available=dict(self.inputs() if resolved_inputs is None else resolved_inputs,**(retained_inputs or {}))
        input_handles=[name.removeprefix('/inputs/') for name in input_handles]
        native = 'case_replay_selection.json' in available
        if native:
            # The retained code may explicitly select a new sealed observation
            # by argv/input_updates. Its exact companions must follow it even
            # when the rest of the old job's bindings stay frozen.
            literals=self.script_input_names(argv,scripts)
            addressed = r'(?:draft_[0-9a-f]{64}_|probe_[0-9a-f]{20}_[0-9a-f]{64}_)[A-Za-z0-9_.-]+'
            explicit = [arg.removeprefix('/inputs/') for arg in argv
                        if arg.startswith('/inputs/') and NAME.fullmatch(arg.removeprefix('/inputs/'))]
            if not reuse_job or not retained_inputs or any(re.fullmatch(addressed,n) for n in [*explicit,*literals]):
                named_args = explicit if not (reuse_job and retained_inputs) else [
                    n for n in explicit if re.fullmatch(addressed,n) or n in retained_inputs]
                # A literal addressed artifact in Python is as explicit as an
                # argv mount. Resolve its sealed identity through the role.
                for name in sorted(literals):
                    if name=='original_native_reference.npz' and name in available:
                        named_args.append(name)
                    elif re.fullmatch(addressed,name) and self.resolve_input:
                        if name in available:
                            named_args.append(name)
                            continue
                        receipt=self.resolve_input(name)
                        if receipt is not None:
                            available[name]=(Path(receipt['path']),{'sha256':receipt['sha256']})
                            named_args.append(name)
                # One explicitly named observation. Resolve only companions with the
                # same sealed identity. Never select a control from observation data.
                for item in dict.fromkeys([*named_args,*input_handles]):
                    if item in ('draft_execution.npz','retained_draft_execution.npz') and control_parent:
                        prefix=item.removesuffix('execution.npz')
                        optional={prefix+n for n in ('EXECUTION.json','protocol.json','response.npz')}
                    elif re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',item) and control_parent:
                        prefix=item.removesuffix('execution.npz')
                        optional={prefix+n for n in ('EXECUTION.json','protocol.json','DRAFT_RESPONSE.npz')}

                    elif re.fullmatch(r'probe_[0-9a-f]{20}_[0-9a-f]{64}_result[.]json',item):
                        prefix=item.removesuffix('result.json')
                        optional={prefix+n for n in ('model.mjb','poses.npz','BINDINGS.json')}
                    else:
                        continue
                    if self.resolve_input:
                        for name in sorted(optional-set(available)):
                            row=self.resolve_input(name)
                            if row is not None:available[name]=(Path(row['path']),{'sha256':row['sha256']})
                    if optional.issubset(available) and 'original_native_reference.npz' in available:
                        named_args.extend([*sorted(optional),'original_native_reference.npz'])
                # An addressed observation may be measured alongside its parent.
                # Bind its own sealed reference without changing the output parent.
                if control_parent and self.resolve_input:
                    drafts={x.removesuffix('execution.npz') for x in [*named_args,*input_handles]
                            if re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',x)}
                    if len(drafts)>1:
                        refs={key:self.resolve_input('preflight_'+key[6:]+'reference.npz')
                              for key in drafts}
                        primary=control_parent['reference_sha256']
                        if any(x and x['sha256']==primary for x in refs.values()):
                            for key,row in refs.items():
                                if not row or row['sha256']==primary:continue
                                name=key+'reference.npz'
                                available[name]=(Path(row['path']),{'sha256':row['sha256']})
                                named_args.append(name)
                input_handles = list(dict.fromkeys([*input_handles, *named_args]))
            aliases_used = self.replay_mounts(available, input_handles,
                                             script_inputs=self.script_input_names(argv, scripts))
        else:
            aliases_used = {}
        if native:
            # Plain names refer only to the same verified compiled inputs. The
            # command and artifact receipts keep the canonical names as well.
            fixed = ('model.mjb','reference.npz','INITIALIZATION.npz','BINDINGS.json')
            aliases = {name:'compiled_'+name for name in input_handles if name in fixed
                       and name not in available and 'compiled_'+name in available}
            for name,canonical in aliases.items():
                available[name] = available[canonical]
                if canonical not in input_handles:
                    input_handles.append(canonical)
        if self.resolve_input:
            for name in set(input_handles) - available.keys():
                row = self.resolve_input(name)
                if row is not None:
                    available[name] = (Path(row['path']), {'sha256': row['sha256']})
        if native and control_parent:
            # Use the selected, verified parent for the exporter even if the chosen handle
            # is a named probe or a retained preflight. Never shadow an explicit conflict.
            handle=control_parent['reference_handle']
            aliases={'compiled_reference.npz':handle,'compiled_model.mjb':control_parent['model_handle']}
            if handle.startswith(('probe_','preflight_')):
                prefix=handle.removesuffix('reference.npz')
                for suffix in ('INITIALIZATION.npz','BINDINGS.json'):
                    if prefix+suffix in input_handles:
                        aliases['compiled_'+suffix]=prefix+suffix
            for alias,name in aliases.items():
                if name==alias or name not in available:continue
                if alias in input_handles and alias in available:
                    if file_hash(available[alias][0])!=file_hash(available[name][0]):
                        raise ToolFeedbackError('Explicit compiled input differs from the selected control parent: '+alias)
                available[alias]=available[name]
                if alias not in input_handles:input_handles.append(alias)
        if unknown := sorted(set(input_handles)-available.keys()):
            near = dict.fromkeys(name for bad in unknown for name in difflib.get_close_matches(bad, available, n=3))
            choices = list(near) or list(available)[:12]
            boundary = ''
            if native:
                catalog = self.native_mounts(available)
                if any('actual_' in name or name.startswith('draft_') for name in unknown):
                    actual = {key:[row['handle'] for row in value['inputs']]
                              for key,value in catalog['actual'].items()}
                    draft = [row['handle'] for row in catalog['draft']]
                    boundary = (f' Current diagnostic mounts: {draft}. Actual replay mounts by role: {actual}. '
                                f'Retained diagnostic: {catalog["retained_draft"]}. Use its explicit handles only '
                                'for that preflight, or run the current draft to produce its own archive.')
                if reuse_job and unknown == ['actual_execution.npz'] and not control_output:
                    prior = json.loads((self.job(reuse_job)/'REQUEST.json').read_bytes())
                    current = available.get('draft_execution.npz')
                    ident = Path(current[0]).parent.name if current else ''
                    addressed = f'draft_{ident}_execution.npz'
                    if (self.resolve_input and re.fullmatch('[a-f0-9]{64}', ident)
                            and not prior.get('control_parent') and not prior.get('control_output')
                            and {'actual_execution.npz','draft_execution.npz'}.issubset(prior['inputs'])
                            and '/inputs/draft_execution.npz' in prior['argv']):
                        selected = self.resolve_input(addressed)
                        if selected and Path(selected['path']) == Path(current[0]):
                            suggestion = json.dumps({'reuse_job':reuse_job,'input_updates':{'draft_execution.npz':addressed},'reason':reason})
                            raise ToolFeedbackError(
                                'No active actual_execution.npz for this draft. To compare the archived Job replay '
                                'with this draft, keep the old input and change only the draft argument: '+suggestion)
            raise ToolFeedbackError(f'Unknown input handles {unknown}. Pass a registered handle in input_handles '
                                    f'and use its exact mount path inside the script. Available handles: {choices}.'
                                    +boundary)
        if 'task_card.json' in available:
            input_handles.append('task_card.json')
        elif phase_id is not None:
            raise ToolFeedbackError('This role has no reviewed task card. Use the source operation intake first.')
        sources={key:available[key][0] for key in input_handles}
        expected = dict(expected_input_digests or {})
        if expected.keys() - sources.keys():
            raise ToolFeedbackError('Bind expected_input_digests by exact handle and include each in input_handles.')
        attachments = {}
        for name, path in sources.items():
            witness = available[name][1]
            for member, row in (witness or {}).get('contact_archive_members', {}).items():
                if member in sources or (member in attachments and attachments[member] != row):
                    raise ToolFeedbackError('Conflicting sealed endpoint contact archive members.')
                attachments[member] = row
            if witness is not None and name in expected and witness['sha256'] != expected[name]:
                alternatives = [other for other, (_, record) in available.items()
                                if record is not None and record.get('sha256') == expected[name]]
                offer = f' Handles with the requested bytes: {alternatives}.' if alternatives else ''
                raise ToolFeedbackError(f'{name} now binds {witness["sha256"][:12]}; '
                                        f'you requested {expected[name][:12]}.{offer} '
                                        'Refresh inspect_case_workspace to choose the intended candidate.')
            signature = witness['sha256'] if witness is not None else expected.get(name)
            if signature is not None:
                expected[name] = signature
        if phase_id is not None:
            packet=json.loads(sources['task_card.json'].read_text())
            phases={phase['id']:phase for phase in packet['card']['phases']}
            if phase_id not in phases:
                raise ToolFeedbackError(f'Choose a source phase from read_source_operation: {list(phases)}')
        code_root=Path(__file__).resolve().parents[3]
        self.work.mkdir(parents=True,exist_ok=True)
        self.jobs.mkdir(exist_ok=True)
        before_jobs=self._job_directory_stamp()
        handle=reserved_job or os.urandom(12).hex()
        folder=self.jobs/handle
        for name in ('inputs','code','artifacts'):
            (folder/name).mkdir(parents=True)
        try:
            bindings = dict(
                inputs={name:self.snapshot(path,relative_path(folder/'inputs',name),expected.get(name))
                        for name,path in sources.items()},
                code={name:self.snapshot(path,relative_path(folder/'code',name),(expected_code_digests or {}).get(name)) for name,path in scripts.items()})
            for name, row in attachments.items():
                record = self.snapshot(row['path'], relative_path(folder/'inputs', name), row['sha256'],
                                       sealed_archive_member=True)
                bindings['inputs'][name] = dict(record, contact_archive_member=True)
        except (OSError, ToolFeedbackError):
            shutil.rmtree(folder)
            raise
        for name,record in bindings['inputs'].items():
            if (evidence := available.get(name, (None, None))[1]) is not None:
                for field in ('evidence_handle', 'observation', 'origin_job', 'origin_artifact',
                              'origin_request_sha256', 'origin_result_sha256', 'contact_archive_member'):
                    if field in evidence:
                        record[field] = evidence[field]
        request=dict(argv=argv,**bindings,timeout_s=timeout_s,source_root=str(code_root),
                     reason=reason,work=str(work_directory or self.work),phase_id=phase_id)
        if aliases_used:
            request['input_aliases'] = aliases_used
        if declared_outputs:
            request['declared_outputs'] = list(declared_outputs)
        if control_parent:
            # All exact digests are checked before starting the process.
            for k in ('reference','model'):
                name=control_parent[k+'_handle']
                if bindings['inputs'][name]['sha256']!=control_parent[k+'_sha256']:
                    shutil.rmtree(folder)
                    raise ToolFeedbackError('Control parent changed before workbench computation.')
            request['control_parent']=control_parent
            request['control_output']=control_output
        if reuse_job:request['reused_job']=reuse_job
        if shared_code:request['shared_code']=shared_code
        dump(folder/'REQUEST.json',request)
        self._remember_launched_job(folder/'REQUEST.json',before_jobs)
        bootstrap=('import sys;sys.path.insert(0,sys.argv[1]);'
                   'from agent_retarget.rua.case_workbench import worker;'
                   'from pathlib import Path;worker(Path(sys.argv[2]))')
        try:
            process=subprocess.Popen([sys.executable,'-c',bootstrap,str(code_root/'src'),str(folder)],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                start_new_session=True)
        except OSError as error:
            dump(folder/'RESULT.json',dict(status='infrastructure_error',error=str(error)))
        else:
            dump(folder/'WORKER.json',dict(pid=process.pid))
        return self.poll(handle,wait_s=wait_s)

    def snapshot(self, source, target, expected=None, *, sealed_archive_member=False):
        source = Path(source)
        signature=file_hash(source)
        if expected is not None and expected != signature:
            raise ToolFeedbackError('A selected input changed before it was copied. Refresh inspect_case_workspace.')
        if sealed_archive_member:
            if source.name != f'CONTACTS.{expected}.arrow' or source.is_symlink():
                raise ToolFeedbackError('Only a declared content-addressed contact shard can be staged this way.')
            target.parent.mkdir(parents=True, exist_ok=True)
            previous = source.stat()
            try:
                os.link(source, target)
            except OSError:
                pass  # Use the existing signed copy fallback across filesystems.
            else:
                current = target.stat()
                if ((previous.st_dev, previous.st_ino, previous.st_size, previous.st_mtime_ns) !=
                        (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)):
                    raise ToolFeedbackError('A contact shard changed while its read-only snapshot was mounted.')
                return dict(sha256=signature, bytes=current.st_size)
        cache=self.root/'input_cache'/signature
        cache.parent.mkdir(exist_ok=True)
        if not cache.is_file() or file_hash(cache)!=signature:
            with tempfile.NamedTemporaryFile(dir=cache.parent,delete=False) as temp:
                pending=Path(temp.name)
            try:
                shutil.copyfile(source,pending)
                if file_hash(pending)!=signature:
                    raise ToolFeedbackError('A selected input changed while it was copied. Refresh its current handle.')
                pending.replace(cache)
            finally:
                pending.unlink(missing_ok=True)
        target.parent.mkdir(parents=True,exist_ok=True)
        os.link(cache,target)
        return dict(sha256=signature,bytes=target.stat().st_size)

    @staticmethod
    def command_output(folder, job):
        output = folder/'output.log'
        try:
            with output.open('rb') as stream:
                size = os.fstat(stream.fileno()).st_size
                offset = max(0, size-10_000)
                stream.seek(offset)
                tail = stream.read(size-offset).decode(errors='replace')
        except FileNotFoundError:
            return {}
        return dict(output_tail=tail, command_output=dict(
            job=job, path='/job/output.log', bytes=size, tail_offset_bytes=offset))

    def poll(self, job, wait_s=0):
        folder=self.job(job)
        result=folder/'RESULT.json'
        now=time.monotonic()
        deadline=now+wait_s
        program_deadline=current_program_deadline.get()
        if program_deadline is not None:
            # Leave time to return the original result and let the current
            # program submit its next action or commit its current progress.
            deadline=min(deadline, max(now,program_deadline-1.0))
        interval=.1
        status=None
        while not result.is_file() and time.monotonic()<deadline:
            status=self.job_status(folder)
            if status!='running':break
            remaining=deadline-time.monotonic()
            if remaining<=0:break
            time.sleep(min(interval,remaining))
            interval=min(.5,interval*1.5)
        if not result.is_file():
            status = self.job_status(folder)
            response = dict(job=job, status=status, **self.command_output(folder, job))
            if status in ('launch_interrupted', 'worker_exited'):
                response['next'] = 'Retain this job and inspect its files before starting a replacement.'
            if not result.is_file():
                return response
        data=json.loads(result.read_text())
        request=json.loads((folder/'REQUEST.json').read_text())
        command_output = self.command_output(folder, job)
        tail = command_output.pop('output_tail', '')
        files=[str(path.relative_to(folder/'artifacts')) for path in sorted((folder/'artifacts').rglob('*'))
               if path.is_file() and not path.is_symlink()][:60]
        result = dict(job=job, **data, output_tail=tail, artifacts=files, phase_id=request.get('phase_id'),
                      bindings={key:request[key] for key in ('inputs','code')})
        if request.get('control_parent'):result['control_parent']=request['control_parent']
        if request.get('reused_job'):result['reused_job']=request['reused_job']
        if slot:=self._source_slot(request,job):result['editable_source']=slot
        if status:=data.get('status'):
            if status in ('completed','failed','missing_result','no_feasible_solution'):
                result['continue_command']=dict(tool='run_case_command',arguments=dict(reuse_job=job,
                    reason=('Keep the prior replay via reuse_job and input_updates from draft_execution.npz to the new addressed draft argument. Omit input_handles for that comparison.'
                            if not request.get('control_parent') and not request.get('control_output')
                            and {'actual_execution.npz','draft_execution.npz'}.issubset(request['inputs'])
                            and '/inputs/draft_execution.npz' in request['argv']
                            else 'Pinned inputs. For the new draft pass input_handles with current aliases.'
                            if any(k.startswith('draft_') for k in request['inputs']) else
                            'Continue the retained computation; change only the necessary inputs/argv_updates if needed.')))
        if sealed := data.get('artifact_sha256'):
            result['sealed_artifacts'] = [dict(job=job,path=path,sha256=signature)
                                          for path,signature in sealed.items()]
            # Recognize only explicitly declared, sealed control packets, including those emitted by a Skill.
            # Never choose between alternatives or apply a control here. The native probe still verifies every binding.
            proposals=[]
            if data.get('status')=='completed':
                for path in request.get('declared_outputs',()):
                    if path not in sealed or not path.endswith('.json'):continue
                    try:
                        target=relative_path(folder/'artifacts',path)
                        if not target.is_file() or file_hash(target)!=sealed[path]:continue
                        packet=json.loads(target.read_bytes())
                        from .native_workbench_edits import waypoint_rows
                        if waypoint_rows(packet) is not None:
                            if isinstance(packet,list) and (request.get('control_output')!=path or not request.get('control_parent')):continue
                        elif not isinstance(packet,dict) or not isinstance(packet.get('edits'),list) or not packet['edits'] or packet.get('schema') not in ('rua.native_control_edits.v1','rua.native_control_edits.v2'):continue
                        proposals.append(dict(job=job,path=path,sha256=sealed[path]))
                    except (OSError,ValueError,TypeError):continue
            if len(proposals)==1:
                result['control_edit_artifact']=proposals[0]
            elif proposals:
                result['control_edit_artifacts']=proposals
            if proposals:
                result['control_use']='Pass control_edit_artifact directly from this receipt into the chosen probe or draft. Omit preflight_id to use the recorded exact control parent; choose phase, object and window. Do not read or retype the control array. No control has been applied yet.'
        result.update(command_output)
        if data['status'] == 'failed':
            result['input_mount_paths'] = {name: '/inputs/' + name for name, record in request['inputs'].items()
                                           if not isinstance(record, dict) or not record.get('contact_archive_member')}
            error = re.search(r'^([A-Za-z_][\w.]*(?:Error|Exception)|StopIteration)(?:: (.*))?$',
                              tail.rstrip().split('\n')[-1], re.MULTILINE)
            if error:
                locations = re.findall(r'File "(/code/[^"\n]+|<string>)", line (\d+)', tail)
                result['script_error'] = dict(type=error[1], message=(error[2] or '')[:500])
                if request.get('shared_code'):
                    from .workbench_learning import material_failure_hint
                    hint=material_failure_hint(folder,request,tail)
                    if hint:result['script_error']['hint']=hint
                if locations:
                    source, line = locations[-1]
                    result['script_error'].update(source=source, line=int(line))
        if files:
            result['artifact_access'] = 'Use the returned job and exact relative artifact path with read_case_file (text) or observe_case_artifact (image).'
        return result

    def view(self, job, path, reason):
        from PIL import Image

        folder=self.job(job)
        if not (folder/'RESULT.json').is_file():
            raise ToolFeedbackError('Wait for this case command to finish before presenting its diagnostic view')
        target=relative_path(folder/'artifacts',path)
        try:
            with Image.open(target) as image:
                if image.format not in ('PNG','JPEG','WEBP'):
                    raise ValueError('A saved PNG, JPEG or WebP diagnostic is required')
                image.verify()
        except OSError as error:
            raise ToolFeedbackError('Choose an existing rendered image in this command result') from error
        signature=file_hash(target)
        result_path = folder/'RESULT.json'
        declared = json.loads(result_path.read_text()).get('artifact_sha256', {}).get(Path(path).as_posix())
        if declared is not None and signature != declared:
            raise ToolFeedbackError('The diagnostic image changed after the workbench command finished.')
        request_path = folder/'REQUEST.json'
        request = json.loads(request_path.read_text())
        handle=f'workbench_{job}_{signature[:12]}'
        record=dict(image_handle=handle,image_sha256=signature,kind='case_workbench_diagnostic',reason=reason,
                    phase_id=request.get('phase_id'), origin_job=job, origin_result_sha256=file_hash(result_path))
        index=self.images()
        if handle in index:
            return index[handle]['record']
        index[handle]=dict(record=record,path=str(target))
        dump(self.root/'IMAGES.json',index)
        return record

    def operation_tools(self):
        if self.tool_names is None:
            return {}
        from .operation_skill_library import workbench_tool_groups
        return workbench_tool_groups(self.tool_names())

    def installed_methods(self):
        source=Path(__file__).resolve().parents[3]
        mounted=Path('library/skills/review-native-transition')
        files=('SKILL.md', 'INVOCATION.md', 'scripts/transition_audit.py', 'scripts/fit_visible_rim.py')
        methods=[]
        if all((source/mounted/name).is_file() for name in files):
            visible=Path('/project')/mounted
            methods.append(dict(name='review-native-transition',
                when='Check an observed turn, hand-to-support transfer, edge-constrained approach or local reference edit.',
                guide=str(visible/'SKILL.md'), invocation=str(visible/'INVOCATION.md'),
                scripts={name:dict(path=str(visible/'scripts'/name),sha256=file_hash(source/mounted/'scripts'/name))
                         for name in ('transition_audit.py', 'fit_visible_rim.py')},
                read_details_argv=['cat',str(visible/'INVOCATION.md')],
                run_argv=['python',str(visible/'scripts/transition_audit.py'),'/code/request.json','/result/report.json'],
                readback='Use read_case_file with the completed job and report.json.'))
        script = 'scripts/observe_relation.py'
        guide_name = 'RELATION.md'
        if all((source/mounted/name).is_file() for name in (script, guide_name)):
            visible = Path('/project')/mounted
            methods.append(dict(name='observe-semantic-relation',
                when='A source checkpoint specifies a grip, a directed part or a wrist relation that is hard to judge in FK or replay.',
                guide=str(visible/guide_name), invocation=str(visible/guide_name),
                scripts={Path(script).name:dict(path=str(visible/script),sha256=file_hash(source/mounted/script))},
                read_details_argv=['cat',str(visible/guide_name)],
                run_argv=['python',str(visible/script),'/code/request.json','/result'],
                readback='Inspect report.json and observe the listed F*.png with observe_case_artifact.'))
        mounted=Path('library/skills/verify-assembly-interfaces')
        script='scripts/inspect_compiled_interfaces.py'
        if all((source/path).is_file() for path in (
            mounted/'SKILL.md', mounted/script, Path('src/agent_retarget/rua/compiled_attachments.py'),
        )):
            visible=Path('/project')/mounted
            methods.append(dict(name='verify-assembly-interfaces',
                when='Measure each required seam or mount on the compiled visual and applicable collision surfaces.',
                guide=str(visible/'SKILL.md'), invocation=str(visible/'SKILL.md'),
                scripts={Path(script).name:dict(path=str(visible/script),sha256=file_hash(source/mounted/script))},
                read_details_argv=['cat',str(visible/'SKILL.md')],
                run_argv=['python',str(visible/script),'/code/connections.json','/result/connections.json'],
                readback='Read connections.json with the completed job. Inspect unresolved and failed sites separately.'))
        mounted=Path('library/skills/measure-native-contact-stability')
        script='scripts/measure_stability.py'
        if all((source/path).is_file() for path in (
            mounted/'SKILL.md', mounted/'INVOCATION.md', mounted/script,
            Path('src/agent_retarget/rua/contact_stability.py'),
        )):
            visible=Path('/project')/mounted
            methods.append(dict(name='measure-native-contact-stability',
                when='Locate grasp slip, abrupt support transfer or motion after release in an independent native replay.',
                guide=str(visible/'SKILL.md'), invocation=str(visible/'INVOCATION.md'),
                scripts={Path(script).name:dict(path=str(visible/script),sha256=file_hash(source/mounted/script))},
                read_details_argv=['cat',str(visible/'INVOCATION.md')],
                run_argv=['python',str(visible/script),'/code/request.json','/result/report.json'],
                readback='Read report.json and inspect the listed peak time against the same original source node.'))
        mounted=Path('library/skills/probe-native-contact-repair')
        script='scripts/probe_repair.py'
        if all((source/path).is_file() for path in (
            mounted/'SKILL.md', mounted/'INVOCATION.md', mounted/script,
            Path('src/agent_retarget/rua/contact_repair.py'),
            Path('src/agent_retarget/rua/contact_stability.py'),
        )):
            visible=Path('/project')/mounted
            methods.append(dict(name='probe-native-contact-repair',
                when='Try a bounded native revision around the earliest grasp slip or load-transfer failure.',
                guide=str(visible/'SKILL.md'), invocation=str(visible/'INVOCATION.md'),
                scripts={Path(script).name:dict(path=str(visible/script),sha256=file_hash(source/mounted/script))},
                read_details_argv=['cat',str(visible/'INVOCATION.md')],
                run_argv=['python',str(visible/script),'/code/request.json','/result/report.json'],
                readback='Read report.json, then independently replay justified candidates on the full source clock.'))
        return methods

    def run_installed_method(self, name, request, input_handles, reason, phase_id, wait_s=0):
        """Use released scripts with the same immutable job snapshots as local code."""
        selected = next((row for row in self.installed_methods() if row['name'] == name), None)
        if selected is None:
            raise ToolFeedbackError('Choose an installed method from read_operation_method or read_case_workbench_method.')
        if not isinstance(request, dict):
            raise ToolFeedbackError('Pass the method invocation JSON as request and select its current input handles.')
        expected = None
        if name == 'review-native-transition' and request.get('operation') in ('grip_path_draft', 'draft_windows'):
            required = {'protocol', 'execution_receipt', 'execution_receipt_sha256', 'reference_version'}
            required |= {'model', 'archive'} if request['operation']=='grip_path_draft' else {'response'}
            if 'scope' in request or not required <= request.keys() or 'preflight_id' in request:
                request = self.bind_draft_scope(request, input_handles)
                request, input_handles, expected = self.resolve_draft_method(request, input_handles, phase_id)
        runner = selected['run_argv']
        script_name = Path(runner[1]).name
        script = selected['scripts'][script_name]
        runtime = Path(__file__).resolve().parents[3]
        path = runtime / Path(script['path']).relative_to('/project')
        if file_hash(path) != script['sha256']:
            raise ToolFeedbackError('The released script differs from the installed method.')
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root, prefix='installed-method-') as folder:
            request_file = Path(folder)/Path(runner[2]).name
            dump(request_file,request)
            job = self.launch([runner[0],'/code/'+script_name,*runner[2:]],input_handles,
                              {script_name:path,request_file.name:request_file},reason,300,wait_s,phase_id,
                              expected_input_digests=expected, declared_outputs=(Path(runner[-1]).name,) if runner[-1] != '/result' else ('report.json',))
        return dict(job, installed_method='installed:'+name, installed_script_sha256=script['sha256'])

    def bind_draft_scope(self, request, handles):
        """Resolve omitted engineering arguments against one sealed draft."""
        request = dict(request)
        preflight = request.pop('preflight_id', None)
        version = request.get('reference_version')
        if preflight is not None:
            if not re.fullmatch(r'[0-9a-f]{64}', preflight) or not self.resolve_input:
                raise ToolFeedbackError('Supply the exact draft or preflight ID shown in the receipt.')
            record = self.resolve_input('preflight_'+preflight+'_reference.npz')
            if not record:
                raise ToolFeedbackError('The selected preflight reference is unavailable.')
            actual = record.get('reference_version', record['sha256'])
            if version is not None and version != actual:
                raise ToolFeedbackError('The specified preflight and reference_version identify different controls.')
            version = request['reference_version'] = actual
        inputs = self.inputs()
        scopes = [request['scope']] if 'scope' in request else ['current', 'retained']
        choices = {}
        available = []
        for scope in scopes:
            if scope not in ('current','retained'):
                raise ToolFeedbackError('Choose scope=current or retained.')
            card = (self.draft_grip(scope, inputs=inputs) if request['operation']=='grip_path_draft'
                    else self.draft_response(scope, inputs))
            if card is None:
                continue
            args = card['arguments']
            bound = args['request']
            available.append(dict(scope=scope, reference_version=bound['reference_version']))
            if version is not None and version != bound['reference_version']:
                continue
            if handles and not set(h.removeprefix('/inputs/') for h in handles) <= set(args['input_handles']):
                continue
            if any(k in request and request[k]!=bound[k] for k in bound if k!='operation'):
                continue
            identity = (bound['reference_version'], bound['execution_receipt_sha256'])
            choices.setdefault(identity, scope)
        if len(choices)!=1:
            raise ToolFeedbackError('Select one matching existing draft using scope=current or retained and its reference_version. Available: '
                                    + str(available))
        request['scope'] = next(iter(choices.values()))
        return request

    def resolve_draft_method(self, request, handles, phase_id):
        scope, operation = request['scope'], request.get('operation')
        if scope not in ('current','retained') or operation not in ('draft_windows','grip_path_draft'):
            raise ToolFeedbackError('Choose scope=current or retained and operation=draft_windows or grip_path_draft.')
        inputs = self.inputs()
        if operation == 'draft_windows':
            invocation = self.draft_response(scope, inputs)
            allowed = {'queries'}
            if 'queries' not in request:
                required = {'object_id','window_s'}
                if not phase_id or not required <= request.keys():
                    raise ToolFeedbackError('Supply queries, or phase_id with object_id and window_s.')
                query = {key:request[key] for key in ('object_id','window_s','relative_to','sides') if key in request}
                if 'side' in request:
                    side=request['side']
                    if side not in ('left','right') or query.get('sides',[side])!=[side]:
                        raise ToolFeedbackError('Choose one consistent observed hand.')
                    query['sides']=[side]
                request = {key:value for key,value in request.items() if key not in query and key!='side'}
                request['queries'] = [dict(phase_id=phase_id, **query)]
        else:
            invocation = self.draft_grip(scope, inputs=inputs)
            allowed = {'object_id','window_s','sides'}
            if not {'object_id','window_s'} <= request.keys():
                raise ToolFeedbackError('Supply object_id and window_s for the palm-relative check.')
        if invocation is None:
            raise ToolFeedbackError(f'No {scope} {operation} evidence. Inspect the available candidate scopes.')
        arguments = invocation['arguments']
        bound = arguments['request']
        request = dict(request)
        if 'side' in request:
            side = request.pop('side')
            if side not in ('left','right') or request.get('sides',[side]) != [side]:
                raise ToolFeedbackError('Choose one hand in side, or list sides; do not contradict the chosen hand.')
            request['sides'] = [side]
        if handles and not set(h.removeprefix('/inputs/') for h in handles) <= set(arguments['input_handles']):
            raise ToolFeedbackError(f'Those handles do not match the {scope} draft. '
                                    f'Use {arguments["input_handles"]} or omit input_handles to resolve that scope.')
        for key in set(request) - allowed - {'scope','operation','reference_version'}:
            if key not in bound or request[key] != bound[key]:
                raise ToolFeedbackError(f'{key} does not match the mounted {scope} draft. '
                                        'Choose the bound scope or made-explicit historical input.')
            del request[key]
        if request.get('reference_version', bound['reference_version']) != bound['reference_version']:
            raise ToolFeedbackError(f'The {scope} draft changed. Read this method again for its current reference_version.')
        handles = arguments['input_handles']
        expected = {key:inputs[key][1]['sha256'] if inputs[key][1] else file_hash(inputs[key][0])
                    for key in handles}
        return dict(bound, **{key:request[key] for key in allowed if key in request}), handles, expected

    @staticmethod
    def draft_method_call(scope, arguments):
        request = arguments['request']
        return dict(tool='run_case_skill', arguments=dict(
            name=arguments['name'], input_handles=[], reason=arguments['reason'],
            request=dict(scope=scope, operation=request['operation'])))

    def current_draft_grip(self):
        return self.draft_grip('current')

    def draft_grip(self, scope, *, inputs=None):
        """Address a current or retained diagnostic through its own declared inputs."""
        inputs = self.inputs() if inputs is None else inputs
        if scope == 'current':
            handles = ('compiled_model.mjb', 'draft_execution.npz', 'draft_protocol.json', 'draft_EXECUTION.json')
        elif scope == 'retained':
            handles = ('retained_draft_model.mjb', 'retained_draft_execution.npz',
                       'retained_draft_protocol.json', 'retained_draft_EXECUTION.json')
        else:
            raise ValueError('Use the current or retained diagnostic scope.')
        if any(name not in inputs for name in handles):
            return None
        receipt, witness = inputs[handles[3]]
        protocol = json.loads(inputs[handles[2]][0].read_bytes())
        reference_version = protocol['reference_sha256']
        rows = protocol.get('object_bindings', []) + protocol.get('passive_scene_bindings', [])
        response = handles[1].replace('_execution.npz', '_response.npz')
        layout = {handles[1]: 'Executed states and controls: qpos, qvel, ctrl, reference_source_time_s.'}
        if response in inputs:
            layout[response] = 'Object poses and contact-group loads: source_time_s, pose_world_xyz_wxyz, wrench_world_com.'
        receipt_sha256 = witness['sha256'] if witness else file_hash(receipt)
        arguments = dict(name='installed:review-native-transition', input_handles=list(handles),
                         reason='Measure palm-relative movement from the existing control draft',
                         request=dict(operation='grip_path_draft', reference_version=reference_version,
                             execution_receipt_sha256=receipt_sha256,
                             model='/inputs/'+handles[0], archive='/inputs/'+handles[1],
                             protocol='/inputs/'+handles[2], execution_receipt='/inputs/'+handles[3]))
        return dict(name='run_case_skill', evidence_scope=scope, operation='grip_path_draft',
                    call=self.draft_method_call(scope, arguments), arguments=arguments,
                    object_ids=[row['object_id'] for row in rows], input_layout=layout,
                    fill=dict(object_id='Compiled target ID in the draft', window_s='[start, end] on the source clock',
                              sides='Relevant source hand(s), e.g. ["right"]; omit to inspect modeled sides'),
                    readback='Poll the returned job; once completed read report.json in that job.',
                    use='Run only if object–palm movement would distinguish slip, regrasp or following the hand.')

    def draft_response(self, scope, inputs):
        prefix = 'retained_' if scope == 'retained' else ''
        response, protocol, receipt = (prefix+name for name in
                                       ('draft_response.npz','draft_protocol.json','draft_EXECUTION.json'))
        handles = [response, protocol, receipt, 'task_card.json']
        if any(name not in inputs for name in handles):
            return None
        path, seal = inputs[receipt]
        config = json.loads(inputs[protocol][0].read_bytes())
        rows = config.get('object_bindings', []) + config.get('passive_scene_bindings', [])
        arguments = dict(name='installed:review-native-transition', input_handles=handles,
                         reason='Compare executed object movement and grouped loads in selected source windows',
                         request=dict(operation='draft_windows', reference_version=config['reference_sha256'],
                             execution_receipt_sha256=seal['sha256'] if seal else file_hash(path),
                             response='/inputs/'+response, protocol='/inputs/'+protocol,
                             execution_receipt='/inputs/'+receipt))
        return dict(name='run_case_skill', operation='draft_windows', evidence_scope=scope,
                    call=self.draft_method_call(scope, arguments), arguments=arguments,
                    object_ids=[row['object_id'] for row in rows],
                    fill=dict(queries='Array of {phase_id, object_id, window_s?, relative_to?, sides?} on the source clock. '
                                      'For one window pass phase_id to the tool, object_id and window_s to request.'),
                    readback='Poll the job and read report.json. No new control integration.',
                    use='Check the object response before choosing a new trial or a more specific contact analysis.')

    def method(self):
        source=Path(__file__).resolve().parents[3]
        guide=source/'library/skills/operate-case-workbench/SKILL.md'
        result=dict(guidance=guide.read_text(),installed_methods=self.installed_methods(),operation_tools=self.operation_tools())
        if self.tool_names is not None and 'operation_working_set' in self.tool_names():
            from .operation_workspace import shelf
            result['method_topics']=shelf(self.tool_names())
        details=guide.with_name('TOOL_METHODS.md')
        if details.is_file():
            visible=Path('/project/library/skills/operate-case-workbench')/details.name
            result['tool_methods']=dict(path=str(visible),read_details_argv=['cat',str(visible)])
        return result

    def tools(self, *, bind_digests=True, mount_artifacts=True, seal_outputs=True,
              command_argument_limit=16000, command_argument_minimum=0, control_outputs=False):
        items=lambda schema,maximum:dict(type='array',items=schema,maxItems=maximum)
        text=dict(type='string',maxLength=256000)
        path=dict(type='string',minLength=1,maxLength=400)
        argument=dict(type='string',minLength=command_argument_minimum,maxLength=command_argument_limit)
        job=dict(type='string',pattern='^[a-f0-9]{24}$')
        wait=dict(type='number',minimum=0,maximum=3600)
        def tool(name,description,callback,required,optional=None):
            spec=obj(required)
            spec['properties'].update(optional or {})
            return Tool.from_callable(name,description,callback,spec,dict(type='object'))
        registered = [
            tool('read_case_workbench_method','Read how to author, execute and inspect case-local diagnostics and carry their results into the current stage.',self.method,{}),
            tool('inspect_case_workspace','List inputs with their exact handle (use with run_case_command) and mount_path (use in the command). '+
                 ('Use the exact path in argv. List additional dependencies only if absent from argv.' if control_outputs else
                  'Copy the exact handle and mount_path pair shown for the current model.'),self.inventory,{}),
            tool('write_case_file','Write or edit source code, data or notes in the case workspace.',self.write,
                 dict(path=path,text=text)),
            tool('read_case_file','Read a page of a case script, report or result. Use /code/name or /job/argv/2 with its submitted job, including failed jobs; or an exact workbench:ID/script.',self.read_file,dict(path=path),
                 dict(start_line=dict(type='integer',minimum=1),lines=dict(type='integer',minimum=1,maximum=200),
                      start_column=dict(type='integer',minimum=0),
                      job=dict(type=['string','null'],pattern=job['pattern']),
                      **({'expected_sha256':dict(type='string',pattern='^[a-f0-9]{64}$')} if bind_digests else {}))),
            tool('run_case_command','Launch a local command with chosen immutable inputs and code. code_files accepts local filenames or a published workbench:ID (all its scripts) or workbench:ID/script; import its modules from /code, without rewriting them. Use real argv and save artifacts under /result. If a calculation normally finds no feasible control, exit normally and save no_feasible_solution.json with status, reason, and counterexample, without a control packet; genuine errors remain errors. Returns a persistent Job. Use wait_s when the next action needs the result; use reuse_job for a local change.',
                 self.run,dict(argv=dict(type='array',items=argument,minItems=1,maxItems=128),
                     input_handles=items(WORD,48),code_files=items(path,24),
                     reason=dict(type='string',minLength=1,maxLength=1000)),
                 dict(timeout_s=dict(type='number',minimum=1,maximum=3600),wait_s=wait,
                      phase_id=dict(type=['string','null'],minLength=1,maxLength=120),
                      **({'declared_outputs': items(path,24)} if seal_outputs else {}),
                      **({'control_output': dict(type='string',minLength=1,maxLength=400,
                                  description='Declared /result JSON waypoint list or v1/v2 control proposal; consume returned control_edit_artifact directly.'),
                          'control_reference': dict(type='string',maxLength=180,description='Exact preflight ID or reference handle; default current selected control parent.')} if control_outputs else {}),
                      **({'expected_input_digests': dict(type='object', maxProperties=48,
                            additionalProperties=dict(type='string',pattern='^[a-f0-9]{64}$'))}
                         if bind_digests else {}))),
            tool('poll_case_command','Read status, or wait up to wait_s for the real result within the remaining program time. A running job remains resumable.',
                 self.poll,dict(job=job),dict(wait_s=wait)),
            tool('observe_case_artifact','Queue an actual diagnostic image generated by a completed command. Compare it with permitted source/current-native observations for decisions.',
                 self.view,dict(job=job,path=path,reason=WORD)),
        ]
        if control_outputs:
            command=next(t for t in registered if t.name=='run_case_command')
            command.arguments['properties']['input_handles']['description'] = (
                'For a new native job, use [] when the files are already explicit /inputs/ paths in argv. '
                'List other registered dependencies used inside the script or JSON.')
            command.arguments['properties']['reuse_job']=dict(type='string',pattern=job['pattern'],
                description="Keeps code, inputs and outputs by default. control_output replaces the old control filename. A new declared_outputs list replaces old outputs, [] keeps only stdout unless control_output is set. To change parents pass explicit inputs.")
            replacement=dict(type='object',additionalProperties=False,required=['old','new'],
                             properties=dict(old=dict(type='string',minLength=1,maxLength=command_argument_limit),
                                             new=dict(type='string',maxLength=command_argument_limit)))
            command.arguments['properties']['argv_updates']=dict(type='object',maxProperties=16,
                additionalProperties=dict(anyOf=[argument,dict(type='object',additionalProperties=False,
                    required=['replace'],properties=dict(replace=items(replacement,16)))]),
                description='With reuse_job, replace an argument or apply exact unique text replacements to that argument.')
            command.arguments['properties']['input_updates']=dict(type='object',maxProperties=16,
                propertyNames=dict(type='string',pattern=NAME.pattern),additionalProperties=WORD,
                description='With reuse_job, replace selected exact evidence input handles and their exact argv mount paths. Retained inputs keep their parent. To rebind an addressed draft argument give the new control_reference and full input_handles.')
            command.arguments['required']=['reason']
            command.arguments['anyOf']=[{'required':['reuse_job']},{'required':['argv','code_files']}]
            command.arguments['properties']['wait_s']['description']=(
                'When the next action needs this result, wait here within the current program budget. '
                'Omit to keep working independently; the returned Job remains resumable.')
        if bind_digests:
            registered.extend([
                tool('search_case_files', 'Find literal text with line locations in your current case files.',
                     self.search, dict(text=WORD), dict(in_path=dict(type=['string','null'],maxLength=400),
                                                      max_matches=dict(type='integer',minimum=1,maximum=100))),
                tool('edit_case_file', 'Replace one exact span of a case-authored file reviewed at the supplied digest.',
                     self.edit, dict(path=path, expected_sha256=dict(type='string',pattern='^[a-f0-9]{64}$'),
                                     old_text=dict(type='string',minLength=1,maxLength=256000),new_text=text)),
            ])
        if mount_artifacts:
            registered.append(tool('mount_case_artifact',
                'Reuse a successful same-role job result under /inputs without reading it into the model or running the old job again. '
                'Pass the returned handle in the next command. Current model/reference admission still applies.',
                self.mount_artifact, dict(job=job, path=path),
                dict(expected_sha256=dict(type='string',pattern='^[a-f0-9]{64}$'),sha256=dict(type='string',pattern='^[a-f0-9]{64}$'))))
        return registered


@lru_cache(maxsize=32)
def _installed_author_inputs(assets_path, assets_sha256):
    from .prelude_delivery import read
    from .scene_asset_patch import installed_author_source

    values = {}
    assets = read(dict(path=assets_path, sha256=assets_sha256))
    for index, (key, asset) in enumerate(sorted(assets.items())):
        try:
            code = installed_author_source(asset.get('asset_provenance', {}))
        except (KeyError, OSError, ValueError):
            continue
        if code is not None:
            name = re.sub(r"[^A-Za-z0-9._-]", "_", key)[:70]
            values[f'compiled_author_{name}_{index:03d}.py'] = code
    return values


def compiled_inputs(adapter, *, prepared=None, execution=None):
    """Expose only declared current-stage artifacts, with stable command aliases."""
    names=('model.mjb','reference.npz','INITIALIZATION.npz','INITIALIZATION.json',
           'EMBODIMENT_SWITCH.json','OBJECT_REFERENCE.npz',
           'RECONSTRUCTED_BACKGROUND.json','BACKGROUND_BINDINGS.json','BINDINGS.json','SUPPORTS.json',
           'SCENE_MEMBERSHIP.json','ASSETS.json','ASSET_CAPABILITIES.json','COLLISION_PROVIDER.json',
           'TRAJECTORY_LINEAGE.json','OPERATION_CONTACTS.json',
           'execution.npz','EXECUTION.json','protocol.json','NATIVE_REPLAY.npz','REPLAY.json')
    result={}
    if adapter:
        for name,attribute in (('motion.npz','motion_path'),('geometry.npz','geometry_path'),
                               ('scene.json','observed_scene'),('bundle.json','manifest')):
            if path:=getattr(adapter,attribute,None):
                result[name]=path
        for index,(object_id,path) in enumerate(getattr(adapter,'meshes',{}).items()):
            if Path(path).name:
                suffix=Path(path).suffix
                result[f'object_{index:03d}_{re.sub(r"[^A-Za-z0-9._-]", "_", str(object_id))[:70]}{suffix}']=path
    if prepared:
        directory = Path(prepared)
        result.update({f'compiled_{name}':directory/name for name in names})
        assets = directory/'ASSETS.json'
        if assets.is_file():
            result.update(_installed_author_inputs(str(assets), file_hash(assets)))
        membership = directory/'SCENE_MEMBERSHIP.json'
        if membership.is_file():
            signature = json.loads(membership.read_text()).get('model_sha256')
            if signature:
                result['compiled_model.mjb'] = dict(path=directory/'model.mjb', sha256=signature)
    if execution:
        directory = Path(execution)
        receipt = directory/'EXECUTION.json'
        recorded = json.loads(receipt.read_text()).get('input_sha256', {}) if receipt.is_file() else {}
        for name in (*names, 'CONTACTS.json'):
            path = directory/name
            result[f'actual_{name}'] = dict(path=path, sha256=recorded[name]) if name in recorded else path
        from ..retarget.contact_evidence import ReplayContacts
        contact_path = directory/'CONTACTS.json'
        if contact_path.is_file() and ReplayContacts.is_indexed(contact_path):
            contacts = ReplayContacts(contact_path, recorded.get('CONTACTS.json'))
            result['actual_CONTACTS.json']['contact_archive_members'] = {
                Path(path).name: dict(path=path, sha256=signature) for path, signature in contacts.bindings.items()
                if Path(path).name != contacts.path.name}
    return result
