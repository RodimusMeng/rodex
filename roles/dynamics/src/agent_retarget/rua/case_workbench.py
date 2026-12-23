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


def _command_exception(tail):
    """A worker may flush stdout after its uncaught Python traceback."""
    error_line=r'^([A-Za-z_][\w.]*(?:Error|Exception)|StopIteration)(?:: (.*))?$'
    # Preserve the original last-line reader for non-Python commands and
    # partial logs, and prefer the real exception when stdout follows it.
    part=tail.rpartition('\nTraceback (most recent call last):\n')
    if part[1]:
        block=part[2]
    elif tail.startswith('Traceback (most recent call last):\n'):
        block=tail.split('\n',1)[-1]
    else:
        block=''
    if re.search(r'^  File "[^"\n]+", line [0-9]+',block,re.MULTILINE):
        hit=re.search(error_line,block,re.MULTILINE)
        if hit:return hit
    return re.search(error_line,tail.rstrip().split('\n')[-1])


def file_hash(path):
    from .perception import digest
    return digest(path)


def output_name(name):
    if not isinstance(name,str):
        raise ToolFeedbackError('Give a result file relative to /result/.')
    name=name.removeprefix('/result/')
    if any(part in ('.','..') or not NAME.fullmatch(part) for part in name.split('/')):
        raise ToolFeedbackError('Choose one file inside /result/ with no empty or parent components.')
    return name


def _python_position(argv):
    # Inspect only the retained invocation. Do not run env, a shell, or a probe.
    if not argv:return None
    pos=0
    if argv[0] in ('env','/usr/bin/env'):
        pos=1
        if pos<len(argv) and argv[pos]=='--':pos+=1
        while pos<len(argv) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',argv[pos]):pos+=1
        if pos<len(argv) and argv[pos]=='--':pos+=1
    if pos>=len(argv) or not re.fullmatch(r'python(?:[0-9.]+)?',Path(argv[pos]).name):return None
    return pos


def _python_entry_index(argv):
    pos=_python_position(argv)
    if pos is None:return None
    pos+=1
    while pos<len(argv):
        arg=argv[pos]
        if arg=='-c' or not arg.startswith('-'):return pos
        if arg=='--':return pos+1 if pos+1<len(argv) and not argv[pos+1].startswith('-') else None
        if arg in ('-W','-X'):
            pos+=2
            continue
        if not re.fullmatch(r'-(?:[bBdEiIOPqRsStuvx]+|W.+|X.+)',arg):return None
        pos+=1
    return None


def inline_python_source_index(argv):
    pos=_python_entry_index(argv)
    if pos is not None and argv[pos]=='-c' and pos+1<len(argv) and argv[pos+1].strip():return pos+1
    return None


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
    from agent_retarget.storage_pressure import wait_for_storage
    request=json.loads((folder/'REQUEST.json').read_text())
    # Do not spend the sandbox execution timeout waiting for storage.
    wait_for_storage()
    start=time.monotonic()
    exit_code=None
    status='infrastructure_error'
    problem=None
    try:
        scratch=folder/'scratch'
        scratch.mkdir(mode=0o700,exist_ok=True)
        args=runner(request['argv'],Path(request['work']),folder/'inputs',folder/'code',folder/'artifacts',
                    Path(request['source_root']))
        if 'execution_code'in request:
            from .library_jobs import scoped_command
            args=scoped_command(args,folder,request)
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


class _NamedInputs(dict):
    """One lookup only. Resolve an accepted image only when the exact alias is named."""
    def __init__(self, core, images):
        super().__init__(core)
        self._images=images
        self._checked=set()

    def select(self, keys):
        wanted={k for k in keys if isinstance(k,str) and k.startswith('image_') and k not in self._checked and not dict.__contains__(self,k)}
        if wanted:
            self.update(self._images(wanted))
            self._checked.update(wanted)
        return self

    def __contains__(self, key):
        return dict.__contains__(self.select((key,)),key)

    def __getitem__(self, key):
        return dict.__getitem__(self.select((key,)),key)

    def get(self, key, default=None):
        return dict.get(self.select((key,)),key,default)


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

    def _command_inputs(self, retained=None, *, current=None):
        # Overlay retained files before considering live aliases. Keep the lookup
        # private to this invocation; later calls see new files and changed digests.
        scope=self.named_inputs() if current is None else current
        values=_NamedInputs(scope, self._named_images) if isinstance(scope,_NamedInputs) else dict(scope)
        if retained:
            values.update(retained)
        return values

    def _choices(self, available):
        # Preserve complete error hints, even for a typo in a picture filename.
        if isinstance(available,_NamedInputs):
            for key,value in self._named_images(None).items():
                available.setdefault(key,value)
        return available

    def _named_images(self, wanted):
        return {k:v for k,v in self._observation_inputs(wanted).items() if NAME.fullmatch(k) and v[0].is_file()}

    def _observation_inputs(self, wanted=None):
        values={}
        select=getattr(self.evidence,'for_names',None)
        observations=select(wanted) if wanted is not None and select is not None else self.evidence()
        for handle,(path,receipt) in observations.items():
            alias='image_'+hashlib.sha256(handle.encode()).hexdigest()[:20]+Path(path).suffix
            if wanted is not None and alias not in wanted:continue
            if isinstance(receipt, dict):
                witness={key:receipt[key] for key in IMAGE_INPUT_FIELDS if key in receipt}
                record=dict(evidence_handle=handle,sha256=receipt['image_sha256'],observation=witness)
            else:
                record=dict(evidence_handle=handle,sha256=receipt)
            values[alias]=(Path(path).resolve(),record)
        return values

    def inputs(self):
        return self._current_inputs(include_images=True)

    def named_inputs(self):
        # A full inventory still consumes all evidence. A method card tests
        # only named aliases and does not need the entire observation archive.
        if getattr(self.inputs,'__func__',None) is not CaseWorkbench.inputs:
            return self.inputs()
        core=self._current_inputs(include_images=False)
        if any(name.startswith('image_') for name in core):
            return self.inputs()  # Preserve original name precedence on collision.
        return _NamedInputs(core, self._named_images)

    def _current_inputs(self, *, include_images):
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
        if include_images:values.update(self._observation_inputs())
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

    def _export_names(self):
        # List names only on explicit inventory calls. A changed directory invalidates
        # the name cache. Payloads, permissions and public views are never cached.
        import os, heapq
        from .history_index import HANDLE
        folder=self.root.parent/'history_exports'
        try:
            st=folder.stat()
            stamp=(st.st_dev,st.st_ino,st.st_mtime_ns,st.st_ctime_ns)
            previous=getattr(self,'_history_names',None)
            if previous and previous[0]==stamp:return previous[1]
            names=[]
            with os.scandir(folder) as entries:
                for e in entries:
                    if HANDLE.fullmatch(e.name) and e.is_file():
                        try:names.append((e.stat().st_mtime_ns,e.name))
                        except FileNotFoundError:continue
            recent=tuple(name for _,name in heapq.nlargest(6,names))
            self._history_names=(stamp,(len(names),recent))
            return self._history_names[1]
        except FileNotFoundError:return 0,()

    def _history_inventory(self,inputs,query=None):
        if not self.resolve_input:return {}
        from .history_index import HANDLE
        if query and HANDLE.fullmatch(query):
            # Match an old known handle without traversing all exports.
            total,keys=None,(query,)
        else:
            try:total,keys=self._export_names()
            except OSError:return {}
        rows=[]
        for name in keys:
            if name in inputs:continue
            # Use the session resolver. Kinematics may expose a role-filtered
            # public view with its own size and digest.
            try:
                receipt=self.resolve_input(name)
                if receipt is not None:
                    rows.append(dict(handle=name,mount_path='/inputs/'+name,sha256=receipt['sha256'],
                                     bytes=Path(receipt['path']).stat().st_size))
            except (OSError,ValueError,ToolFeedbackError):
                # A missing or damaged historical leaf cannot mask ordinary inputs.
                # Direct reads still validate it and surface the original error.
                continue
        if not rows:return {}
        note=('These exact exported inputs are directly readable/mountable. For any older known handle, call inspect_case_workspace(input_handle=...).'
              if getattr(self,'exact_inventory',True) else 'Use a known exact mount_path with read_case_file or an input handle with run_case_command.')
        return dict(history_exports=rows,history_export_note=note,
                    **(dict(history_exports_total=total) if total is not None else {}))

    def _inventory_input(self,name):
        if not isinstance(name,str) or not NAME.fullmatch(name):
            raise ToolFeedbackError('Supply the original input handle, not a path.')
        from .history_index import HANDLE
        # Resolve a named export with the very same session authorization as launch.
        if self.resolve_input and HANDLE.fullmatch(name):
            row=self.resolve_input(name)
            if row:return {name:(Path(row['path']),dict(sha256=row['sha256']))}
        found=self.named_inputs().get(name)
        if found is not None:return {name:found}
        if self.resolve_input and not HANDLE.fullmatch(name):
            row=self.resolve_input(name)
            if row:return {name:(Path(row['path']),dict(sha256=row['sha256']))}
        raise ToolFeedbackError('Choose an exact known input handle from its original receipt.')

    def inventory(self, input_handle=None):
        inputs=self.inputs() if input_handle is None else self._inventory_input(input_handle)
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
        if input_handle is not None:
            return {'inputs':measurements,'exact_input':True}
        exported=self._history_inventory(inputs)
        measurements.extend(exported.get('history_exports',()))
        native = self.native_mounts(inputs)
        if native is not None and self.tool_names is not None and 'run_case_skill' in self.tool_names():
            native['available_methods'] = [
                method for scope in ('current', 'retained')
                for method in (self.draft_grip(scope, inputs=inputs), self.draft_response(scope, inputs))
                if method is not None
            ]
            native['method_catalog'] = 'read_operation_method'
        return dict(inputs=measurements,**exported,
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

    @staticmethod
    def _submitted_reads(entry,job,source=None):
        """Already registered files only. Never disclose a process path or read an executable."""
        argv=entry.get('argv') or ()
        if not isinstance(argv,list) or len(argv)<2:return {}
        out={}
        code=entry.get('code') or {}
        def add(key,p):
            if not isinstance(p,str) or not p.startswith('/code/'):return
            name=p[6:]
            if not NAME.fullmatch(name) or not name.endswith(('.py','.json')):return
            sig=(code.get(name)or{}).get('sha256')
            if isinstance(sig,str) and re.fullmatch('[0-9a-f]{64}',sig):
                out[key]=dict(path=p,job=job,expected_sha256=sig)
        slot=_python_entry_index(argv)
        # The submitted cwd can be /code. Accept only a single registered
        # basename here. Never turn an arbitrary path into a mount by basename.
        executable=argv[slot] if slot is not None else ''
        bare=executable.removeprefix('./')
        if bare in code and NAME.fullmatch(bare):
            executable='/code/'+bare
        declared=executable.startswith('/code/') and executable.endswith('.py')
        if source and source.startswith('/code/'):
            add('read_source',source)
        if declared:
            if 'read_source' not in out:add('read_source',executable)
            # Keep the same narrow two registered request-file names.
            if slot+1<len(argv) and argv[slot+1] in ('/code/request.json','/code/connections.json'):
                add('read_request',argv[slot+1])
        elif slot is None and isinstance(argv[1],str) and argv[1].endswith('.py') and 'read_source' not in out:
            add('read_source',argv[1])
        return out


    @staticmethod
    def _observation_replacement_hint(request, position, old, new):
        argv=request['argv']
        if position!=inline_python_source_index(argv) or request.get('code'):
            return ''
        old_handle=old.removeprefix('/inputs/')
        new_handle=new.removeprefix('/inputs/')
        parent=request.get('control_parent') or {}
        protected={'task_card.json','case_replay_selection.json','source_card.json','SOURCE_CARD.json',
                   'BINDINGS.json','INITIALIZATION.npz','model.mjb',parent.get('reference_handle'),parent.get('model_handle')}
        inputs=request['inputs']
        if (not NAME.fullmatch(new_handle) or not NAME.fullmatch(old_handle) or new_handle in inputs
                or old_handle not in inputs or old_handle in protected or new_handle in protected
                or new_handle in ('.','..') or old_handle.startswith('candidate_')
                or old_handle.endswith(('INITIALIZATION.npz','BINDINGS.json','.mjb'))
                or inputs[old_handle].get('contact_archive_member') or inputs[old_handle].get('evidence_handle')
                or old_handle in argv[position] or '/inputs/'+old_handle in argv[:position]):return ''
        slots=[s['argv_slot'] for s in CaseWorkbench._submitted_input_slots(request)
               if s['handle']==old_handle and s['argv_slot']>position]
        if len(slots)!=1:return ''
        return (f' The saved input {old_handle!r} is argv slot {slots[0]}. '
                f'For a registered mounted observation replacement omit argv_updates and use '
                f'input_updates={{{old_handle!r}: {new_handle!r}}}. This keeps the saved script unchanged.')

    def _control_reuse_hint(self, request, reference, current):
        """Offer a full remount on a rejected change of parent. Never select a trial or run code."""
        parent=request.get('control_parent') or {}
        old=parent.get('reference_sha256')
        name=(reference or '').removeprefix('/inputs/')
        if not old or not name or not self.resolve_input:return ''
        if re.fullmatch('[0-9a-f]{64}',name):name='preflight_'+name+'_reference.npz'
        try:
            available=current()
            if 'case_replay_selection.json' not in available:return ''
            if name=='compiled_reference.npz':
                p,rec=available['case_replay_selection.json']
                if rec and file_hash(p)!=rec['sha256']:return ''
                sel=json.loads(p.read_bytes())
                if not sel.get('current_preflight'):return ''
                name='preflight_'+sel['current_preflight']+'_reference.npz'
            target=self.resolve_input(name) if re.fullmatch(
                r'(?:preflight_[a-f0-9]{64}|probe_[a-f0-9]{20}_[a-f0-9]{64})_reference[.]npz',name) else None
            if not target or old==target['sha256']:return ''
            chosen=target['preflight_id']
            if not re.fullmatch('[a-f0-9]{64}',chosen) or target.get('reference_version')!=target['sha256']:return ''
            msg=(f' Saved reference {old[:12]} differs from selected {target["sha256"][:12]}. '
                 'To keep the saved inputs omit control_reference. To change parent keep control_reference, '
                 'give explicit input_handles instead of replacing compiled aliases.')
            if reference.removeprefix('/inputs/')=='compiled_reference.npz':return msg
            slots=self._submitted_input_slots(request)
            if len(slots)!=1 or not re.fullmatch('probe_[a-f0-9]{20}_[a-f0-9]{64}_result[.]json',slots[0]['handle']):
                return msg
            slot=slots[0]['argv_slot']
            candidates=[]
            for key,(path,rec) in available.items():
                if not re.fullmatch('control_witness_[a-f0-9]{20}[.]json',key) or not rec:continue
                if path.stat().st_size>1024*1024 or file_hash(path)!=rec['sha256']:continue
                row=json.loads(path.read_bytes())
                if row.get('preflight_id')!=chosen or row.get('reference_version')!=target['sha256']:continue
                pid=row.get('probe_id','')
                if not re.fullmatch('[a-f0-9]{64}',pid) or key!='control_witness_'+pid[:20]+'.json':continue
                handle=f'probe_{chosen[:20]}_{pid}_result.json'
                card=row['workbench_inputs']
                if card['result.json']['handle']!=handle or card['reference.npz']['sha256']!=target['sha256']:continue
                got=self.resolve_input(handle)
                if (not got or got.get('preflight_id')!=chosen or got.get('reference_version')!=target['sha256']
                        or got['sha256']!=card['result.json']['sha256']):continue
                candidates.append((handle,row['object_id'],row['window_s']))
                if len(candidates)>1:break
            if len(candidates)!=1:return msg+f' The saved trial path is argv_updates[{str(slot)!r}]. Choose the intended observation explicitly.'
            handle,object_id,window=candidates[0]
            old_input=slots[0]['handle']
            return msg+(f' For {object_id} at {window} s on that parent use '
                        f'input_updates={{{old_input!r}:{handle!r}}}, input_handles=[{handle!r},"original_native_reference.npz"]. '
                        f'Keep your script edits and any other required inputs. Trial slot {slot} stays under input_updates.')
        except (ValueError,KeyError,IndexError,TypeError,OSError,AttributeError,RuntimeError):
            return ''  # An optional hint may never replace the primary error.

    def _full_probe_update(self, old, new, reference):
        # Only an explicit, complete remount may use a probe in place of a probe.
        # A probe never chooses a control parent. Verify both full identities.
        fmt=r'probe_[a-f0-9]{20}_[a-f0-9]{64}_result[.]json'
        if not all(re.fullmatch(fmt,name) for name in (old,new)):return False
        key=reference.removeprefix('/inputs/')
        if re.fullmatch('[0-9a-f]{64}',key):pid=key
        elif re.fullmatch('preflight_[a-f0-9]{64}_reference[.]npz',key):pid=key.split('_')[1]
        elif re.fullmatch('probe_[a-f0-9]{20}_[a-f0-9]{64}_reference[.]npz',key):
            ref=self.resolve_input(key)
            if not ref:return False
            pid=ref.get('preflight_id','')
        else:return False
        if not re.fullmatch('[0-9a-f]{64}',pid) or not new.startswith('probe_'+pid[:20]+'_'):return False
        trial=self.resolve_input(new)
        parent=self.resolve_input('preflight_'+pid+'_reference.npz')
        return bool(trial and parent and parent.get('preflight_id')==trial.get('preflight_id')==pid and
                    parent.get('sha256')==trial.get('reference_version') and parent.get('sha256'))

    @staticmethod
    def _submitted_input_slots(request):
        return [dict(handle=arg.removeprefix('/inputs/'), argv_slot=i)
                for i,arg in enumerate(request['argv']) if isinstance(arg,str) and arg.startswith('/inputs/')
                and arg.removeprefix('/inputs/') in request['inputs']]

    def read_file(self, path, start_line=1, lines=80, job=None, start_column=0, expected_sha256=None):
        version=None
        embedded = re.fullmatch(r'/job/([a-f0-9]{24})/argv/([0-9]{1,3})', path)
        if embedded:
            owner, slot = embedded.groups()
            if job is not None and job != owner:
                raise ToolFeedbackError('The read path and job identify different commands.')
            job = owner
            path = '/job/argv/'+slot
        # This is a public read alias for the worker's combined log, never
        # a sealed artifact. Do not shadow an existing or expected user file.
        if job and path in ('stdout','stdout.txt','/stdout','/stdout.txt','/job/stdout',
                            '/job/stdout.txt','/result/stdout','/result/stdout.txt'):
            root = self.job(job)
            done = root/'RESULT.json'
            if done.is_file():
                name = path.rsplit('/', 1)[-1]
                custom = root/'artifacts'/name
                if (name not in (json.loads(done.read_bytes()).get('artifact_sha256') or {})
                        and name not in (json.loads((root/'REQUEST.json').read_bytes()).get('declared_outputs') or ())
                        and not custom.exists() and not custom.is_symlink()):
                    path = '/job/output.log'
        bound = None
        if path.startswith('/job/argv/'):
            if not job or not re.fullmatch(r'/job/argv/[0-9]{1,3}', path):
                raise ToolFeedbackError('Choose an exact non-executable argv slot and job handle.')
            request_path = self.job(job)/'REQUEST.json'
            raw = request_path.read_bytes()
            request = json.loads(raw)
            slot = int(path.rsplit('/',1)[1])
            if not 0 < slot < len(request['argv']):
                refs=self._submitted_reads(request,job)
                note=' Read submitted files with read_case_file using '+json.dumps(refs,separators=(',',':')) if refs else ''
                raise ToolFeedbackError('Choose an existing non-executable argument position. argv[0] is the executable. The other slots contain argument text, including file paths.'+note)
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
            page = dict(path=path, sha256=signature, start_line=start_line, start_column=start_column,
                        text=''.join(chunks), next_line=next_line, next_column=next_column,
                        next_page=(dict(path=path,start_line=next_line,start_column=next_column,
                                        lines=lines,job=job) if next_line is not None else None))
            code=(request.get('code')or{}).get(source.removeprefix('/code/')) if source.startswith('/code/') else None
            if isinstance(code,dict) and re.fullmatch(r'[0-9a-f]{64}',code.get('sha256')or''):
                page['read_source']=dict(path=source,job=job,expected_sha256=code['sha256'])
                if slot==_python_entry_index(request['argv']):
                    refs=self._submitted_reads(request,job)
                    if 'read_request' in refs:page['read_request']=refs['read_request']
            # Preserve the exact argument text and paging. If this is a
            # parameter, also give the actual script reference, even on an
            # empty page past the end of a path or on recovery.
            if 'read_source' not in page and slot!=inline_python_source_index(request['argv']):
                entry=self._submitted_reads(request,job).get('read_source')
                if entry:
                    page['read_source']=entry
                elif (inline:=inline_python_source_index(request['argv'])) is not None:
                    page['read_source']=dict(job=job,path=f'/job/argv/{inline}',expected_sha256=hashlib.sha256(request['argv'][inline].encode()).hexdigest())
            mounts = self._submitted_input_slots(request)
            if slot==inline_python_source_index(request['argv']) and mounts and start_line==1 and start_column==0:
                page['submitted_input_slots'] = mounts
            elif mount := next((item for item in mounts if item['argv_slot']==slot),None):
                page['submitted_input'] = dict(mount,sha256=request['inputs'][mount['handle']]['sha256'])
            return page
        # The inventory exposes an exact handle and a mount path. Both are
        # accepted for immutable text, without guessing or shadowing local code.
        if job is None and NAME.fullmatch(path) and not (self.work/path).is_file():
            if path in self.named_inputs() or (self.resolve_input and self.resolve_input(path)):
                path='/inputs/'+path
        if path == '/job/output.log':
            if not job:
                raise ToolFeedbackError('Pass the workbench job handle to page its command output.')
            target = self.job(job)/'output.log'
            if target.is_symlink():
                raise ToolFeedbackError('Use an original job log.')
        elif path.startswith('/inputs/'):
            if job:
                raise ToolFeedbackError('Use a result filename with job, or an input mount_path without job.')
            handle = path.removeprefix('/inputs/')
            target, binding = self.named_inputs().get(handle, (None, None))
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
        elif path.startswith(('workbench:','task-code:')):
            if job:
                raise ToolFeedbackError('Use the method ID alone, or supply a job for /code/ paths.')
            from .workbench_learning import published_code
            from .library_jobs import _source_revision
            exact=_source_revision(path)
            version=exact[1] if exact else None
            if version and expected_sha256==version['before']:
                path+='/'+version['script']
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
            name=path
            if job:
                mounted=path.startswith('/result/')
                name=output_name(path) if mounted else path
                seal=folder.parent/'RESULT.json'
                receipt=json.loads(seal.read_bytes()) if seal.is_file() else {}
                proofs=receipt.get('artifact_sha256') or {}
                bound=proofs.get(name,proofs.get(Path(name).as_posix()))
                if mounted and (receipt.get('status')!='completed' or not isinstance(bound,str) or not re.fullmatch('[0-9a-f]{64}',bound)):
                    raise ToolFeedbackError('Choose a sealed /result/ artifact from this completed job.')
            target=relative_path(folder,name)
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
        page=dict(path=path, sha256=signature, start_line=start_line, start_column=start_column, text=''.join(chunks),
                    next_line=next_line, next_column=next_column,
                    next_page=(dict(path=path,start_line=next_line,start_column=next_column,lines=lines,job=job) if next_line is not None else None))

        if version and signature==version['after'] and start_line==1 and not start_column:
            page['source_version']={'request.edits[].script':path,'original_path':path+'/'+version['script'],
                                        'original_sha256':version['before']}
        return page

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
        # A worker can publish its result and exit between the first read
        # and the liveness check. The terminal receipt always wins.
        result = folder / 'RESULT.json'
        if not result.is_file():
            worker = folder / 'WORKER.json'
            if not worker.is_file():
                fallback = 'launch_interrupted'
            else:
                pid = json.loads(worker.read_text())['pid']
                try:
                    argv = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
                except (FileNotFoundError, ProcessLookupError):
                    argv = []
                if argv and argv[-1] == os.fsencode(folder):
                    return 'running'
                fallback = 'worker_exited'
            if not result.is_file():
                return fallback
        data = json.loads(result.read_text())
        if receipt is not None: receipt.update(data)
        return data['status']

    def mount_artifact(self, job, path, expected_sha256=None, sha256=None):
        """Mount an existing same-role result in later jobs without serializing its contents."""
        path=output_name(path)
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
                from .sealed_workbench import begin_inputs, end_inputs
                binding_scope = begin_inputs()
                try:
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
                except BaseException:
                    from .sealed_workbench import discard_private_inputs
                    discard_private_inputs(self.root, staged)
                    raise
                finally:
                    end_inputs(binding_scope)
        record = json.loads((mount/'RECEIPT.json').read_text())
        if (mount.is_symlink() or (mount/'data').is_symlink() or (mount/'RECEIPT.json').is_symlink()
                or record.get('origin_job') != job or record.get('origin_artifact') != path
                or record.get('origin_request_sha256') != file_hash(folder/'REQUEST.json')
                or record.get('origin_result_sha256') != file_hash(result_path)
                or record.get('sha256') != signature or file_hash(mount/'data') != signature):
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
        sealed=(request.parent/'RESULT.json').is_file()
        status=self.job_status(request.parent,receipt=receipt)
        row['status']=status
        # A missing RESULT (including worker_exited or launch_interrupted) is
        # never an immutable terminal result; it must still be rechecked.
        if sealed and status!='running':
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
        if (index:=inline_python_source_index(argv)) is not None:
            return dict(job=job,path=f'/job/argv/{index}',argument=str(index))
        return None

    def recovery_jobs(self):
        """Present recent original jobs without rereading every sealed RESULT."""
        stamp=self._job_directory_stamp()
        if self._recovery_index is None or self._recovery_stamp != stamp:
            self._recovery_index={p:dict(mtime=p.stat().st_mtime,status=None)
                                  for p in self.jobs.glob('*/REQUEST.json')}
            # The worker publishes RESULT only at exit. Ancient sealed jobs
            # outside the visible shelf do not need their JSON bodies read.
            # Visible entries below and all real consumers still open the records.
            self._recovery_unsealed={p for p in self._recovery_index if not (p.parent/'RESULT.json').is_file()}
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
                        if len(recent)>=3 and isinstance(entry.get('control_parent'),dict):
                            pick=entry['control_parent'].get('reference_handle')
                            if isinstance(pick,str) and re.fullmatch(r'preflight_[0-9a-f]{64}_reference[.]npz',pick):
                                row['control_parent']=dict(reference_handle=pick)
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
                    if status!='running' and not recent:
                        row.update(self._submitted_reads(entry,job))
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
                if not count:
                    retained[-1].update(self._submitted_reads(entry,request.parent.name))
                count+=1
                if count==3:break
        return pending + recent + retained

    def bind_control_inputs(self, input_handles, control_reference=None, *, available=None):
        available=self.named_inputs() if available is None else available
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
            selected['preflight_id']=(selection.get('current_preflight') if
                control_reference=='compiled_reference.npz' and
                selection.get('current_reference_version')==selected['reference_sha256'] else None)
        reset=next((h for h in optional if h.endswith('INITIALIZATION.npz') and h in available),None)
        if reset:selected['reset_sha256']=available[reset][1]['sha256'] if available[reset][1] else file_hash(available[reset][0])
        return list(dict.fromkeys([*handles,*required,*(h for h in optional if h in available)])),selected

    def available_script_inputs(self, argv, scripts, *, available=None):
        if available is None:available=self.named_inputs()
        return {key for key in self.script_input_names(argv,scripts) if key in available}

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
        def mount_error(reason):
            if reuse_job and control_reference:
                reason+=self._control_reuse_hint(request,control_reference,current_inputs)
            return ToolFeedbackError(reason)
        def current_inputs():
            nonlocal catalog
            if catalog is None:
                catalog=self.named_inputs()
            return catalog
        retained={}
        scripts={}
        expected_code_digests={}
        shared_code={}
        retained_parent=None
        explicit_argv=argv is not None or bool(argv_updates)
        outputs_explicit=declared_outputs is not None
        method=code_files[0] if not reuse_job and code_files and len(code_files)==1 else None
        # A library call may already have resolved this exact owner's inputs.
        if getattr(method,'history_owner',None) is self:
            catalog=method.history_snapshot
            method.history_owner=method.history_snapshot=None
        replay_aliases=getattr(method,'parent_replay',None)
        rebind_compiled=getattr(method,'compiled_aliases',())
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
            if request.get('input_aliases') or (control_reference and input_handles is not None and request.get('control_parent')):
                from .library_jobs import parent_replay_aliases, compiled_aliases
                named={x.removeprefix('/inputs/') for x in input_handles or ()}
                declared=parent_replay_aliases(request)
                if input_handles is None:
                    if not input_updates or (isinstance(input_updates,dict) and not set(input_updates).intersection((*declared,*declared.values()))):
                        replay_aliases=declared
                elif code_files is None and argv is None:
                    # A full remount discards old input snapshots. Preserve an unmodified
                    # script's role unless the owner explicitly chose the current archive.
                    if declared and 'actual_execution.npz' not in named:
                        replay_aliases=declared
                        input_handles=list(dict.fromkeys([*input_handles,*declared,*declared.values(),
                                                          'parent_actual_EXECUTION.json']))
                    elif declared and 'actual_execution.npz' not in current_inputs():
                        raise ToolFeedbackError('Select a replayed current version, or bind parent_actual_execution.npz for the selected parent.')
                    if control_reference:rebind_compiled=compiled_aliases(request)-named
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
                        position=inline_python_source_index(argv)
                        hint = f' Inline Python is argv_updates key "{position}".' if position is not None else ''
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
                                if count==0 and len(old)<=120 and i==inline_python_source_index(argv):
                                    needle=''.join(old.split())
                                    flat=''.join(source.split())
                                    if needle and flat.count(needle)==1:
                                        at=flat.index(needle)
                                        offsets=[m.start() for m in re.finditer(r'\S',source)]
                                        exact=source[offsets[at]:offsets[at+len(needle)-1]+1]
                                        if len(exact)<=140 and source.count(exact)==1:
                                            hint=f' Whitespace variant in script: {exact!r}.'
                                if count==0 and len(argv_updates)==1 and len(value['replace'])==1 and not input_updates:
                                    hint+=self._observation_replacement_hint(request,i,old,patch['new'])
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
                    draft_pair=all(isinstance(x,str) and re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',x) for x in (old,new))
                    if (not isinstance(old,str) or old not in request['inputs'] or old in input_handles
                            or '/inputs/'+old not in request['argv']
                            or any('/inputs/'+old in x and x!='/inputs/'+old for x in argv)
                            or not (self.resolve_input(new) if draft_pair else self._full_probe_update(old,new,control_reference))):
                        raise ToolFeedbackError('Use complete addressed drafts, or a probe result on the selected control parent.')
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
                        if old not in retained:
                            replaceable = [item for item in self._submitted_input_slots(request)
                                           if item['handle'] in retained and item['handle'] not in protected
                                           and not retained[item['handle']][1].get('contact_archive_member')]
                            raise mount_error(f'Job {reuse_job} does not have old input {old!r}. '
                                                    f'Its replaceable exact input handles and argv slots: {replaceable}. '
                                                    'Use the saved handle as the input_updates key.')
                        if new in retained or old==new:
                            raise ToolFeedbackError(f'Job {reuse_job} already contains input {new!r}. Choose a distinct registered replacement.')
                        if old in protected or retained[old][1].get('contact_archive_member'):
                            raise mount_error('This is a parent, source or archive member binding; use explicit new inputs instead.')
                        row=current.get(new)
                        if row is None and self.resolve_input:
                            got=self.resolve_input(new)
                            if got:row=(Path(got['path']),dict(got))
                        if row is None or not row[0].is_file():
                            raise mount_error('The replacement input is not registered in this case.')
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
                if explicit_argv and shared_code:
                    shared_code={k:{n:v for n,v in row.items() if n!='bound_check'} for k,row in shared_code.items()}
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
            if retained and control_reference is not None:
                choice=control_reference.removeprefix('/inputs/')
                if choice in ('compiled_reference.npz','parent_compiled_reference.npz') and choice in retained:
                    live=current_inputs().get(choice)
                    if live and (live[1]['sha256'] if live[1] else file_hash(live[0]))!=retained[choice][1]['sha256']:
                        raise mount_error('That live reference has advanced. Omit control_reference to keep all snapshots, or pass input_handles and the new reference to rebind.')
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
            if name.startswith(('workbench:','task-code:')):
                from .workbench_learning import published_code
                from .library_jobs import provenance, repeated_mount
                reference=repeated_mount(name,request,argv) if reuse_job else name
                published,digests=published_code(reference)
                for code,path in published.items():
                    if code in scripts and scripts[code]!=path:
                        raise ToolFeedbackError('Two different scripts would have the same /code mount; choose one.')
                    scripts[code]=path
                    expected_code_digests[code]=digests[code]
                    shared_code[code]=provenance(name,code,digests[code])
                continue
            path=relative_path(self.work,name)
            if not path.is_file():
                raise ToolFeedbackError(f'{name!r} is not a local file. For shared scripts use code_files=["workbench:ID"] with the published method ID. For a prior command use reuse_job. For new code write the relative filename first.')
            if name in scripts and scripts[name]!=path:
                raise ToolFeedbackError('Two different scripts would have the same /code mount; choose one.')
            scripts[name]=path
        if shared_code and (not reuse_job or request.get('execution_code') or code_files):
            from .library_jobs import command_sources
            scripts=command_sources(argv,scripts,shared_code,explicit=code_files)
        if input_updates and set(input_updates)&self.script_input_names(argv,scripts):
            raise ToolFeedbackError('An existing script still references the old input. Edit that explicit reference or use the retained argv path.')
        if reuse_job and input_updates:
            for old,new in input_updates.items():
                draft=r'draft_[0-9a-f]{64}_execution[.]npz'
                if not (re.fullmatch(draft,old) and re.fullmatch(draft,new)):continue
                stem=old.removesuffix('execution.npz')
                if stem+'reference.npz' not in request['inputs']:continue
                clock=new.removesuffix('execution.npz')+'reference.npz'
                if clock not in input_handles:input_handles.append(clock)
                if not retained:continue
                literal=self.script_input_names(argv,scripts)
                for suffix in ('reference.npz','protocol.json','DRAFT_RESPONSE.npz','EXECUTION.json'):
                    sibling=stem+suffix
                    if sibling in retained and sibling not in literal and ('/inputs/'+sibling)not in argv:
                        retained.pop(sibling);input_handles.remove(sibling)
                        if expected_input_digests is not None:expected_input_digests.pop(sibling,None)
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
            control_output=output_name(control_output)
            declared_outputs=[output_name(x) for x in declared_outputs]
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
                    raise mount_error('The retained control parent bytes differ. Select the intended parent and construct with explicit new inputs.')
                # A live compiled alias can advance after the earlier job.
                # The retained request and snapshots are authoritative for its
                # continued computation, not today’s current preflight label.
                if 'preflight_id' in retained_parent:
                    selected['preflight_id']=retained_parent['preflight_id']
                else:selected.pop('preflight_id',None)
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
                raise mount_error('The retained control parent bytes differ. Select the intended parent.')
            if retained_parent:
                if 'preflight_id' in retained_parent:
                    selected['preflight_id']=retained_parent['preflight_id']
                else:selected.pop('preflight_id',None)
            if 'compiled_reference.npz' in input_handles and selected['reference_handle']!='compiled_reference.npz':
                current = available.get('compiled_reference.npz')
                if 'compiled_reference.npz' not in rebind_compiled and (not current or file_hash(current[0]) != selected['reference_sha256']):
                    raise mount_error('Use the explicit reference handle. The current compiled reference differs.')
        try:
            return self.launch(argv,input_handles,scripts,reason,300 if timeout_s is None else timeout_s,wait_s,phase_id,
                               expected_input_digests=expected_input_digests,declared_outputs=declared_outputs,
                               retained_inputs=retained,control_parent=selected,control_output=control_output,
                               reuse_job=reuse_job,expected_code_digests=expected_code_digests,shared_code=shared_code,resolved_inputs=catalog,
                               parent_replay=replay_aliases,rebind_compiled=rebind_compiled)
        except ToolFeedbackError as exc:
            if retained and reuse_job and control_reference and str(exc).startswith('Explicit compiled input differs'):
                raise mount_error(str(exc)) from exc
            raise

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
        from .library_jobs import inline
        inline_python = inline(argv) is not None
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
    def script_contract(argv, scripts, *, readers=None):
        """Discover literal input paths and source-specific bindings without executing a script."""
        if _python_position(argv) is None:
            return dict(inputs=[],source_literals=[],dynamic_inputs=False)
        sources=(scripts.inspected[:] if hasattr(scripts,'inspected') else
                 [path.read_bytes() for path in scripts.values() if path.suffix=='.py'])
        code_index=inline_python_source_index(argv)
        if code_index is not None:sources.append(argv[code_index])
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
            reader_calls={}
            for attempt in range(3):
                for node in ast.walk(tree):
                    if not attempt and readers is not None and isinstance(node,(ast.Import,ast.ImportFrom)):
                        for alias in node.names:
                            mod=(node.module+'.' if isinstance(node,ast.ImportFrom) and node.module and not node.level else '')+alias.name
                            root='agent_retarget.rua.probe_trace'
                            for qual,need in ((root+'.object_gt','original_native_reference.npz'),
                                              (root+'.recorded_probe','original_native_reference.npz'),
                                              ('agent_retarget.rua.library_physics.probe_station_reader','probe_station_reader')):
                                if mod==qual or qual.startswith(mod+'.'):
                                    key=alias.asname or alias.name
                                    reader_calls[key+qual[len(mod):]]=need
                    if isinstance(node,(ast.Assign,ast.AnnAssign)):
                        value=constant(node.value) if node.value is not None else None
                        for target in (node.targets if isinstance(node,ast.Assign) else [node.target]):
                            if isinstance(target,ast.Name) and value is not None:env[target.id]=value
            for node in ast.walk(tree):
                if reader_calls and isinstance(node,ast.Call):
                    callee=node.func
                    parts=[]
                    while isinstance(callee,ast.Attribute):
                        parts.append(callee.attr)
                        callee=callee.value
                    if isinstance(callee,ast.Name):
                        need=reader_calls.get('.'.join([callee.id,*reversed(parts)]))
                        if need and (need!='original_native_reference.npz' or not any(k.arg=='original_reference' for k in node.keywords)):
                            readers.add(need)
                if readers is not None and ((isinstance(node,ast.alias) and node.name=='recorded_draft') or
                        (isinstance(node,ast.Attribute) and node.attr=='recorded_draft') or
                        (isinstance(node,ast.Name) and node.id=='recorded_draft')):
                    readers.add('recorded_draft')
                if readers is not None and ((isinstance(node,ast.alias) and node.name=='replay_load_intervals') or
                        (isinstance(node,ast.Attribute) and node.attr=='replay_load_intervals')):
                    readers.add('replay_load_intervals')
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
    def replay_mounts(available, handles, *, script_inputs=(),parent_replay=None,frozen_replay=False):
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
                    if parent_replay and alias=='parent_actual_EXECUTION.json' and canonical in available:
                        # The current replay can also be the selected parent. Do not advertise both roles.
                        available.setdefault(alias,available[canonical])
                    else:mount_alias(alias, canonical)

        # Only a verified Library call declares this role. Preserve the short paths
        # and script bytes, even if a distinct current replay has become available.
        if frozen_replay:
            # The snapshots, including the original paired receipt, are still checked at launch.
            # Never pair them with a new receipt from the live replay catalog.
            aliases_used.update(parent_replay)
        elif parent_replay:
            if not parent or parent['reference_version']!=selection['selected_parent_version']:
                raise ToolFeedbackError('The retained method uses the selected parent replay. Select a replayed parent.')
            for short,key in parent_replay.items():
                if (short not in ('actual_execution.npz','actual_model.mjb','actual_EXECUTION.json','actual_protocol.json')
                        or key!='parent_'+short or short not in handles or key not in handles or key not in available):
                    raise ToolFeedbackError('The selected parent replay is missing its sealed input '+key+'.')
                available[short]=available[key]
                aliases_used.pop(key,None)  # same selected and current versions
                aliases_used[short]=key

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
            if parent_replay and archive in parent_replay and (frozen_replay or role is not parent or 'parent_actual_EXECUTION.json' in handles):continue
            if archive in handles and receipt in available and receipt not in handles:
                handles.append(receipt)
        return aliases_used

    def launch(self, argv, input_handles, scripts, reason, timeout_s, wait_s, phase_id,
               *, expected_input_digests=None, reserved_job=None, work_directory=None, declared_outputs=(),
               retained_inputs=None,control_parent=None,control_output=None,reuse_job=None,
               expected_code_digests=None,shared_code=None,resolved_inputs=None,parent_replay=None,rebind_compiled=()):
        if not reason.strip():
            raise ToolFeedbackError('State the question, calculation or trial this command will address')
        declared_outputs=list(dict.fromkeys(output_name(name) for name in declared_outputs))
        if not argv or not argv[0].strip():
            raise ToolFeedbackError('Specify the executable as the first argument.')
        if any('\0' in arg for arg in argv) or sum(len(arg.encode())+1 for arg in argv) > 128_000:
            raise ToolFeedbackError('Command arguments must be NUL-free and total at most 128000 bytes. '
                                    'Put larger input in a case file and pass its mounted path.')
        available=self._command_inputs(retained_inputs,current=resolved_inputs)
        input_handles=[name.removeprefix('/inputs/') for name in input_handles]
        native = 'case_replay_selection.json' in available
        only_observation=(not native and not control_parent and not control_output and
            not parent_replay and self.resolve_input is not None and
            {'compiled_model.mjb','compiled_BINDINGS.json','original_native_reference.npz'}<=available.keys())
        # Some previous agents retained a complete, sealed replay job but have
        # no live selection pointer. Expose its companions for observation only.
        captured=('actual_execution.npz','actual_EXECUTION.json','actual_model.mjb','compiled_BINDINGS.json')
        captured_replay=(not native and not control_parent and not control_output and not parent_replay
            and not retained_inputs and not reuse_job and
            ('actual_execution.npz'in input_handles or '/inputs/actual_execution.npz'in argv)
            and all(n in available and re.fullmatch('[0-9a-f]{64}',(available[n][1]or{}).get('sha256')or'') for n in captured))
        original='original_native_reference.npz'
        immutable=available.get(original)
        has_original=immutable is not None and bool(re.fullmatch(r'[0-9a-f]{64}',(immutable[1] or {}).get('sha256') or ''))
        # Historical observation-only job with no active replay pointer.
        # Keep explicit argv selections with matching seals. Never infer a parent.
        if not native and not reuse_job and not retained_inputs and not control_parent and not control_output:
            for path in argv:
                if not re.fullmatch(r'/inputs/probe_[0-9a-f]{20}_[0-9a-f]{64}_(?:model[.]mjb|reference[.]npz|INITIALIZATION[.]npz|BINDINGS[.]json|poses[.]npz|result[.]json|contact_events[.]npz)',path):continue
                name=path[8:]
                if (name not in input_handles and name in available and
                        re.fullmatch('[0-9a-f]{64}',(available[name][1]or{}).get('sha256')or'')):
                    input_handles.append(name)
        if native or only_observation or captured_replay or has_original:
            # The retained code may explicitly select a new sealed observation
            # by argv/input_updates. Its exact companions must follow it even
            # when the rest of the old job's bindings stay frozen.
            readers=set()
            literals=set(self.script_contract(argv,scripts,readers=readers)['inputs'])
            # The reader default is the original hand/object GT. Never bind
            # compiled_reference in its place. A retained binding takes priority.
            if has_original and original in readers and original not in input_handles:
                input_handles.append(original)
            reading_draft='recorded_draft' in readers
            addressed = r'(?:draft_[0-9a-f]{64}_|probe_[0-9a-f]{20}_[0-9a-f]{64}_)[A-Za-z0-9_.-]+'
            explicit = [arg.removeprefix('/inputs/') for arg in argv
                        if arg.startswith('/inputs/') and NAME.fullmatch(arg.removeprefix('/inputs/'))]
            selected_draft=reading_draft and any(re.fullmatch(r'(?:retained_)?draft_(?:[a-f0-9]{64}_)?execution[.]npz',n) for n in (*input_handles,*explicit,*literals))
            probe_result=r'probe_[0-9a-f]{20}_[0-9a-f]{64}_result[.]json'
            observed={n for n in (*input_handles,*explicit,*literals) if re.fullmatch(probe_result,n)} if 'probe_station_reader' in readers else set()
            station=next(iter(observed)) if len(observed)==1 else None
            measured=(station and only_observation or selected_draft and (native or only_observation) or ('replay_load_intervals' in readers and
                      ('actual_execution.npz' in input_handles or 'actual_execution.npz' in explicit)))
            if (native or measured) and (not reuse_job or not retained_inputs or selected_draft or any(re.fullmatch(addressed,n) for n in [*explicit,*literals])):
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
                    if item in ('draft_execution.npz','retained_draft_execution.npz') and (control_parent or reading_draft):
                        prefix=item.removesuffix('execution.npz')
                        optional={prefix+n for n in ('EXECUTION.json','protocol.json','response.npz')}
                    elif re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',item) and (control_parent or reading_draft):
                        prefix=item.removesuffix('execution.npz')
                        optional={prefix+n for n in ('EXECUTION.json','protocol.json','DRAFT_RESPONSE.npz')}

                    elif re.fullmatch(probe_result,item):
                        prefix=item.removesuffix('result.json')
                        optional={prefix+n for n in ('model.mjb','poses.npz','BINDINGS.json')}
                    else:
                        continue
                    if self.resolve_input:
                        for name in sorted(optional-set(available)):
                            row=self.resolve_input(name)
                            if row is not None:available[name]=(Path(row['path']),{'sha256':row['sha256']})
                    if reading_draft and item.startswith(('draft_', 'retained_draft_')) and not optional.issubset(available):
                        raise ToolFeedbackError('Selected recorded draft missing its sealed companions: '+', '.join(sorted(optional-set(available))))
                    if optional.issubset(available) and 'original_native_reference.npz' in available:
                        named_args.extend([*sorted(optional),'original_native_reference.npz'])
                    if reading_draft and item.startswith(('draft_','retained_draft_')) and optional.issubset(available):
                        for current in ('compiled_model.mjb','compiled_BINDINGS.json','compiled_reference.npz','original_native_reference.npz'):
                            if current in available:named_args.append(current)
                # The station reader opens the sibling of one named result. It
                # checks the archive against that trace. Comparisons stay explicit.
                if station and station in (*named_args,*input_handles):
                    key=station.removesuffix('result.json')+'contact_events.npz'
                    if key not in available and self.resolve_input:
                        row=self.resolve_input(key)
                        if row is not None:available[key]=(Path(row['path']),{'sha256':row['sha256']})
                    if key in available and re.fullmatch('[0-9a-f]{64}',(available[key][1] or {}).get('sha256') or ''):
                        named_args.append(key)
                # An addressed observation may be measured alongside its parent.
                # Bind its own sealed reference without changing the output parent.
                if control_parent and self.resolve_input:
                    drafts={x.removesuffix('execution.npz') for x in [*named_args,*input_handles]
                            if re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',x)}
                    for key in drafts:
                        name=key+'reference.npz'
                        if name not in input_handles or name in available:continue
                        row=self.resolve_input('preflight_'+key[6:]+'reference.npz')
                        if not row:raise ToolFeedbackError('The selected draft has no unambiguous source reference in this case.')
                        available[name]=(Path(row['path']),{'sha256':row['sha256']})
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
                selected=set(input_handles)|set(named_args)
                if ('replay_load_intervals' in readers and 'actual_execution.npz' in selected
                        and not retained_inputs and not parent_replay):
                    # A positive choice is required. Do not infer an archive or change a control parent.
                    for companion in ('compiled_BINDINGS.json','actual_EXECUTION.json','actual_protocol.json'):
                        if companion in available:named_args.append(companion)
                    if not selected.intersection(('actual_model.mjb','compiled_model.mjb')):
                        for companion in ('actual_model.mjb','compiled_model.mjb'):
                            if companion in available:
                                named_args.append(companion)
                                break
                for archived in sorted(selected):
                    match=re.fullmatch(r'draft_([a-f0-9]{64})_execution[.]npz',archived)
                    if not match:continue
                    prefix=archived.removesuffix('execution.npz')
                    target=prefix+'reference.npz'
                    if target in available or (target not in selected and not reading_draft):continue
                    proto=available.get(prefix+'protocol.json')
                    if proto is None and self.resolve_input:
                        found=self.resolve_input(prefix+'protocol.json')
                        if found:proto=(Path(found['path']),{'sha256':found['sha256']})
                    if not proto:
                        if target in selected:raise ToolFeedbackError('Use the measured draft with its own sealed protocol.')
                        continue
                    source,seal=proto
                    raw=Path(source).read_bytes()
                    from hashlib import sha256 as digest_raw
                    if not seal or not seal.get('sha256') or digest_raw(raw).hexdigest()!=seal['sha256']:
                        raise ToolFeedbackError('The measured draft protocol has changed.')
                    expected_reference=json.loads(raw).get('reference_sha256')
                    if not isinstance(expected_reference,str) or not re.fullmatch('[0-9a-f]{64}',expected_reference):
                        raise ToolFeedbackError('No sealed reference for this observation.')
                    compiled=available.get('compiled_reference.npz')
                    compiled_sha=((compiled[1]or{}).get('sha256') or file_hash(compiled[0])) if compiled else None
                    effective=(control_parent or {}).get('reference_sha256') or compiled_sha
                    if target not in selected and effective==expected_reference:continue
                    if expected_reference==compiled_sha:
                        # The original model reference has these exact bytes. A second name never changes the parent.
                        available[target]=(compiled[0],dict(compiled[1]or{},sha256=expected_reference))
                    else:
                        row=self.resolve_input('preflight_'+match[1]+'_reference.npz') if self.resolve_input else None
                        if not row or row.get('sha256')!=expected_reference:
                            raise ToolFeedbackError('This measured draft requires its own sealed reference. The selected output parent was preserved.')
                        available[target]=(Path(row['path']),{'sha256':expected_reference})
                    named_args.append(target)
                input_handles = list(dict.fromkeys([*input_handles, *named_args]))
        if native:
            aliases_used = self.replay_mounts(available, input_handles, parent_replay=parent_replay,
                                             frozen_replay=bool(parent_replay and retained_inputs),
                                             script_inputs=literals)
        else:
            if parent_replay and not retained_inputs:
                raise ToolFeedbackError('The selected replay requires a current case replay selection.')
            aliases_used = parent_replay or {}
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
        if isinstance(available,_NamedInputs):available.select(input_handles)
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
                # Rebind only the original verified exporter aliases. Owner-supplied
                # input handles and expected_input_digests still check exact bytes.
                if alias in input_handles and alias in available and alias not in rebind_compiled:
                    if file_hash(available[alias][0])!=file_hash(available[name][0]):
                        raise ToolFeedbackError('Explicit compiled input differs from the selected control parent: '+alias)
                available[alias]=available[name]
                if alias not in input_handles:input_handles.append(alias)
        if unknown := sorted(set(input_handles)-available.keys()):
            self._choices(available)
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
                alternatives = [other for other, (_, record) in self._choices(available).items()
                                if record is not None and record.get('sha256') == expected[name]]
                offer = f' Handles with the requested bytes: {alternatives}.' if alternatives else ''
                raise ToolFeedbackError(f'{name} now binds {witness["sha256"][:12]}; '
                                        f'you requested {expected[name][:12]}.{offer} '
                                        'Refresh inspect_case_workspace to choose the intended candidate.')
            signature = witness['sha256'] if witness is not None else expected.get(name)
            if signature is not None:
                expected[name] = signature
        if phase_id is not None:
            try:
                packet=json.loads(sources['task_card.json'].read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                from .sealed_workbench import intact_origin_input
                recovered = intact_origin_input(self.root, sources['task_card.json'], expected.get('task_card.json'), file_hash)
                if recovered is None:
                    raise
                packet=json.loads(recovered[0].read_text())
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
        from .sealed_workbench import begin_inputs, end_inputs
        binding_scope = begin_inputs()
        try:
            mounted={name:self.snapshot(path,relative_path(folder/'inputs',name),expected.get(name))
                     for name,path in sources.items()}
            if shared_code and any(rec.get('bound_check') for rec in shared_code.values()):
                from .library_jobs import bind_check
                argv,shared_code,scripts,expected_code_digests=bind_check(
                    argv,shared_code,mounted,scripts,expected_code_digests)
            bindings = dict(inputs=mounted,
                code={name:self.snapshot(path,relative_path(folder/'code',name),(expected_code_digests or {}).get(name)) for name,path in scripts.items()})
            for name, row in attachments.items():
                record = self.snapshot(row['path'], relative_path(folder/'inputs', name), row['sha256'],
                                       sealed_archive_member=True)
                bindings['inputs'][name] = dict(record, contact_archive_member=True)
            for name,record in bindings['inputs'].items():
                if native and name.startswith('history_'):
                    from .library_history import capture
                    capture(folder/'inputs'/name,record,self)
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
                        raise ToolFeedbackError('Control parent changed before workbench computation.')
                request['control_parent']=control_parent
                request['control_output']=control_output
            if reuse_job:request['reused_job']=reuse_job
            if shared_code:request['shared_code']=shared_code
            if hasattr(scripts,'pinned'):
                if scripts.pinned!={n:v['sha256']for n,v in request['code'].items()}:
                    raise ToolFeedbackError('The selected code changed before input binding. Refresh its source.')
                request['execution_code']=scripts.active
            dump(folder/'REQUEST.json',request)
        except BaseException:
            from .sealed_workbench import discard_private_inputs
            discard_private_inputs(self.root, folder)
            if not os.path.lexists(folder/'REQUEST.json'):
                shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            end_inputs(binding_scope)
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
        from .sealed_workbench import direct, cached, possible, stable_digest
        before = source.lstat() if possible(self.root,source) else None
        signature=stable_digest(source,expected,file_hash,before)
        if before is not None and expected is not None and expected != signature and not sealed_archive_member:
            from .sealed_workbench import intact_origin_input, link_payload, copy_checked, _stable
            recovery = intact_origin_input(self.root, source, expected, file_hash)
            if recovery is not None:
                origin, checked = recovery
                target = Path(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                if link_payload(origin, target):
                    if _stable(target.lstat()) != _stable(checked):
                        target.unlink(missing_ok=True)
                        raise ToolFeedbackError('Original job input changed while being mounted.')
                else:
                    copy_checked(origin, target, expected, file_hash)
                return dict(sha256=expected, bytes=checked.st_size)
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
        if before is not None and direct(self.root, source, Path(target), signature, before):
            return dict(sha256=signature,bytes=before.st_size)
        return cached(self.root/'input_cache',source,Path(target),signature,file_hash)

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
        from .library_jobs import attach_identity
        attach_identity(result,self,request,folder)
        if (source_ref:=self._submitted_reads(request,job).get('read_source')):
            result['read_source']=source_ref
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
            error = _command_exception(tail)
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
                result['script_error'].update(self._submitted_reads(request,job,source if locations else None))
        if files:
            result['artifact_access'] = 'Use the returned job and exact relative artifact path with read_case_file (text) or observe_case_artifact (image).'
            if (result.get('sealed_artifacts') and data.get('status') == 'completed'
                    and self.tool_names is not None and 'mount_case_artifact' in self.tool_names()):
                result['artifact_access'] = 'For text or an image use job and relative path. Mount via mount_case_artifact(**result["sealed_artifacts"][i]).'
        return result

    def view(self, job, path, reason):
        from PIL import Image

        folder=self.job(job)
        if not (folder/'RESULT.json').is_file():
            raise ToolFeedbackError('Wait for this case command to finish before presenting its diagnostic view')
        path=output_name(path)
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


    def transition_control(self, request, control_reference, available):
        # A parent is an explicit selector. Never choose a different draft by recency.
        if control_reference is None:
            return request
        if not isinstance(control_reference,str):
            raise ToolFeedbackError('Use a reference handle or the preflight ID.')
        selected=control_reference.removeprefix('/inputs/')
        raw=re.fullmatch(r'(?:preflight_([0-9a-f]{64})_reference[.]npz|([0-9a-f]{64}))',selected)
        req=dict(request)
        if raw:
            preflight=raw[1] or raw[2]
            if 'preflight_id' in req and req['preflight_id']!=preflight:
                raise ToolFeedbackError('The selected preflight and control_reference conflict.')
            req['preflight_id']=preflight
        else:
            _,parent=self.bind_control_inputs([],control_reference,available=available)
            value=parent['reference_sha256']
            if 'reference_version' in req and req['reference_version']!=value:
                raise ToolFeedbackError('The selected control and reference_version conflict.')
            if 'preflight_id' in req and req['preflight_id']!=parent.get('preflight_id'):
                raise ToolFeedbackError('The selected reference cannot verify this preflight.')
            req['reference_version']=value
        return req

    @staticmethod
    def grip_query(request,phase_id):
        # One co-timed receiver query. Palm motion and actual loaded contact
        # groups are different measurements. This never infers pair forces.
        import math
        if not phase_id or not isinstance(request.get('object_id'),str) or not request['object_id'].strip():
            raise ToolFeedbackError('Supply phase_id and one measured object_id.')
        other=request.pop('relative_to')
        if not isinstance(other,str) or not other.strip() or other==request['object_id']:
            raise ToolFeedbackError('Choose one distinct reference object.')
        if request.pop('supporting_objects',[other])!=[other]:
            raise ToolFeedbackError('For one grip path, supporting_objects must name only the chosen receiver. Use draft_windows for multiple receivers.')
        window=request.get('window_s')
        def finite(v):
            return type(v) in (int,float) and math.isfinite(v)
        if not isinstance(window,list) or len(window)!=2 or not all(map(finite,window)) or window[0]>=window[1]:
            raise ToolFeedbackError('Supply an increasing source time window_s in seconds.')
        if 'preserve_through_s' in request:
            through=request['preserve_through_s']
            if not finite(through) or through>window[0]:
                raise ToolFeedbackError('The described unchanged prefix cannot end later than the requested starting time.')
        query=dict(phase_id=phase_id, object_id=request['object_id'],window_s=window,relative_to=other)
        if 'sides' in request:query['sides']=list(request['sides'])
        if 'queries' in request and request['queries']!=[query]:
            raise ToolFeedbackError('The receiver query must match this grip, object, phase, hand selection and window.')
        request['queries']=[query]

    def transition_inputs(self,scope,operation,request,inputs):
        if operation=='draft_windows':
            return self.draft_response(scope,inputs)
        grip=self.draft_grip(scope, inputs=inputs)
        if grip is None or 'queries' not in request:
            return grip
        response=self.draft_response(scope,inputs)
        if response is None:return None
        a,b=grip['arguments'],response['arguments']
        q,r=a['request'],b['request']
        if any(q[k]!=r[k] for k in ('reference_version','protocol','execution_receipt','execution_receipt_sha256')):
            raise ToolFeedbackError('Palm states and load observations must share the same draft receipt.')
        return dict(grip,arguments=dict(a,request=dict(q,response=r['response']),
                             input_handles=list(dict.fromkeys(a['input_handles']+b['input_handles']))))

    @staticmethod
    def transition_request(request,phase_id):
        """Map equivalent positions of explicit query fields only. Never infer a source phase or archive."""
        req=dict(request)
        if req.get('operation') in (None,'draft_windows','grip_path_draft'):
            for alias,key in (('hand_sides','sides'),('reference_object_id','relative_to')):
                if alias in req:
                    val=req.pop(alias)
                    if key in req and req[key]!=val:
                        raise ToolFeedbackError(alias+' and '+key+' must agree.')
                    req[key]=val
            if 'side' in req:
                single=req.pop('side')
                if 'sides'in req and req['sides']!=[single]:
                    raise ToolFeedbackError('Choose one consistent hand scope.')
                req['sides']=[single]
            if 'sides' in req:
                sides=req['sides']
                if not isinstance(sides,list) or not sides or any(x not in ('left','right') for x in sides):
                    raise ToolFeedbackError('Choose left and/or right hand in sides.')
            if ('operation' not in req and 'hand_sides' in request and 'reference_object_id' in request
                   and 'object_id' in req and 'window_s' in req and 'queries' not in req
                   and (req.get('preflight_id') or req.get('reference_version') or req.get('scope'))
                   and not set(req).intersection({'model','archive','original','revised','response','protocol'})):
                req['operation']='grip_path_draft'
            if req.get('operation')=='grip_path_draft':
                chosen=req.pop('phase_id',None)
                if chosen and phase_id and chosen!=phase_id:
                    raise ToolFeedbackError('The request and tool phase_id must agree.')
                phase_id=chosen or phase_id
                if 'relative_to' in req:
                    CaseWorkbench.grip_query(req,phase_id)
                    return req,phase_id
                if set(req)&{'queries','preserve_through_s'}:
                    raise ToolFeedbackError('For an additional object window give the receiver as relative_to.')
        if 'operation' not in req and 'queries' in req:
            # No other operation of the bound transition script accepts queries.
            req['operation']='draft_windows'
        # Only the object/receiver window reader accepts more than one
        # comparison object in a named draft. No selection by recency.
        if ('operation' not in req and 'relative_to' in req and 'supporting_objects' in req
                and 'object_id' in req and 'window_s' in req and (phase_id or req.get('phase_id'))
                and (req.get('preflight_id') or req.get('reference_version') or req.get('scope'))
                and not set(req).intersection({'model','archive','original','revised','response','protocol'})):
            req['operation']='draft_windows'
        operation=req.get('operation')
        if 'supporting_objects'in req and operation!='draft_windows':
            raise ToolFeedbackError('For a draft use draft_windows. Its supporting_objects are relative position references only, not per-pair loads.')
        if not operation:
            raise ToolFeedbackError(
                'Choose request.operation. For a sealed draft use request={operation:draft_windows,scope:current|retained,'
                'queries:[{phase_id,object_id,window_s,relative_to?,sides?}]} or '
                'request={operation:grip_path_draft,scope:current|retained,object_id,window_s,sides?}.')
        if operation!='draft_windows':
            return req,phase_id
        if 'phase_id' in req and not req['phase_id']:
            raise ToolFeedbackError('Omit phase_id or give a source phase ID.')
        selected=req.pop('phase_id',None)
        if selected and phase_id and phase_id!=selected:
            raise ToolFeedbackError('Use each query.phase_id for multiple windows. Root phase_id conflicts with the tool phase_id.')
        phase_id=selected or phase_id
        if 'queries' not in req:
            if 'object_id' not in req or 'window_s' not in req:
                raise ToolFeedbackError('Supply object_id and window_s, or a queries list. A named phase constrains the whole window.')
            keys=('object_id','window_s','relative_to','sides','side')
            req['queries']=[{k:req.pop(k) for k in keys if k in req}]
        rows=req.get('queries')
        if not isinstance(rows,list) or not rows or not all(isinstance(row,dict)for row in rows):
            raise ToolFeedbackError('Draft queries are a nonempty list of {phase_id,object_id,window_s?,relative_to?,sides?}.')
        rows=[dict(q)for q in rows]
        # Accept a redundant envelope only when it repeats the exact ordered partition.
        if len(rows)>1 and 'object_id' in req and all(q.get('object_id')==req['object_id'] for q in rows):
            req.pop('object_id')
            spans=[q.get('window_s') for q in rows]
            if ('window_s' in req and all(isinstance(t,list) and len(t)==2 for t in spans)
                    and req['window_s']==[spans[0][0],spans[-1][1]]
                    and all(a[1]==b[0] for a,b in zip(spans,spans[1:]))):
                req.pop('window_s')
        for key in ('object_id','window_s','relative_to','sides','side'):
            if key in req:
                if len(rows)!=1 or (key in rows[0] and rows[0][key]!=req[key]):
                    raise ToolFeedbackError('Place '+key+' into each query without contradictory top-level fields.')
                rows[0][key]=req.pop(key)
        for row in rows:
            if 'phase_id' not in row and phase_id:
                row['phase_id']=phase_id
            if ('phase_id' in row and (not isinstance(row['phase_id'],str) or not row['phase_id']
                    or phase_id and row['phase_id']!=phase_id)):
                raise ToolFeedbackError('Choose consistent source phases. Omit the outer phase_id when using different query phases.')
            if not row.get('object_id') or ('phase_id' not in row and row.get('window_s') is None):
                raise ToolFeedbackError('Each draft query needs object_id and a source window_s or explicit phase_id.')
            if 'side' in row:
                hand=row.pop('side')
                if hand not in ('left','right') or row.get('sides',[hand])!=[hand]:
                    raise ToolFeedbackError('Choose one consistent side or sides in this query.')
                row['sides']=[hand]
        if 'supporting_objects' in req:
            refs=req.pop('supporting_objects')
            if len(rows)!=1 or not isinstance(refs,list) or not refs or not all(
                    isinstance(x,str) and x.strip() and x!=rows[0]['object_id'] for x in refs):
                raise ToolFeedbackError('For one object window list the other objects as references, or give separate queries.')
            first=rows[0].get('relative_to')
            if first is not None and (not isinstance(first,str) or not first.strip() or first==rows[0]['object_id']):
                raise ToolFeedbackError('Use a distinct registered receiver.')
            refs=list(dict.fromkeys(([first] if first else [])+refs))
            rows=[dict(rows[0],relative_to=receiver) for receiver in refs]
        for query in rows:
            unexpected=set(query)-{'phase_id','object_id','window_s','relative_to','sides'}
            if unexpected:
                raise ToolFeedbackError('Unsupported draft query fields: '+', '.join(sorted(unexpected))+
                                        '. Use phase_id, object_id, window_s, relative_to and sides.')
        req['queries']=rows
        return req,phase_id

    def run_installed_method(self, name, request, input_handles, reason, phase_id, wait_s=0, *, control_reference=None):
        """Use released scripts with the same immutable job snapshots as local code."""
        selected = next((row for row in self.installed_methods() if row['name'] == name), None)
        if selected is None:
            raise ToolFeedbackError('Choose an installed method from read_operation_method or read_case_workbench_method.')
        if not isinstance(request, dict):
            raise ToolFeedbackError('Pass the method invocation JSON as request and select its current input handles.')
        expected = None
        receiver_set=name=='review-native-transition' and 'supporting_objects' in request
        if name == 'review-native-transition':
            snapshot=self.named_inputs() if control_reference is not None else None
            request=self.transition_control(request,control_reference,snapshot)
            request,phase_id=self.transition_request(request,phase_id)
        if name == 'review-native-transition' and request.get('operation') in ('grip_path_draft', 'draft_windows'):
            required = {'protocol', 'execution_receipt', 'execution_receipt_sha256', 'reference_version'}
            required |= {'model', 'archive'} if request['operation']=='grip_path_draft' else {'response'}
            combined=request['operation']=='grip_path_draft' and 'queries' in request
            if ('scope' in request or not required <= request.keys() or 'preflight_id' in request
                    or combined or control_reference is not None
                    or any('phase_id' not in q for q in request.get('queries',[]))):
                if snapshot is None:snapshot=self.named_inputs()
                request = self.bind_draft_scope(request, input_handles,inputs=snapshot)
                request, input_handles, expected = self.resolve_draft_method(request, input_handles, phase_id,inputs=snapshot)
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
        if receiver_set:
            job['load_scope']='supporting_objects are position references. Loads are by contact group only. No per-receiver force or support conclusion.'
        return dict(job, installed_method='installed:'+name, installed_script_sha256=script['sha256'])

    def bind_draft_scope(self, request, handles, *, inputs=None):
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
        inputs = self.named_inputs() if inputs is None else inputs
        scopes = [request['scope']] if 'scope' in request else ['current', 'retained']
        choices = {}
        available = []
        for scope in scopes:
            if scope not in ('current','retained'):
                raise ToolFeedbackError('Choose scope=current or retained.')
            card = self.transition_inputs(scope,request['operation'],request,inputs)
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

    @staticmethod
    def draft_query_phases(rows, bound, inputs, expected):
        """Split unlabelled source windows only within the selected draft's sealed coverage."""
        import math
        card=json.loads(inputs['task_card.json'][0].read_bytes())
        receipt=json.loads(inputs[bound['execution_receipt'].removeprefix('/inputs/')][0].read_bytes())
        times=card['source']['times_s']
        spans=[(s['id'],times[s['start']],times[s['end']]) for s in card['card']['phases']]
        intervals={p:(lo,hi) for p,lo,hi in spans}
        covered=receipt.get('draft_phase_motion') or {}
        if len(intervals)!=len(spans):
            raise ToolFeedbackError('Source phases must have distinct IDs.')
        result=[]
        for q in rows:
            phase=q.get('phase_id')
            w=q.get('window_s')
            if phase and (phase not in covered or phase not in intervals):
                raise ToolFeedbackError(f'{phase} is outside the selected draft. Choose a covered source phase.')
            if phase and w is None:
                result.append(q)
                continue
            try:
                a,b=map(float,w) if phase else w
                valid=isinstance(w,list) and all(type(t) in (int,float) and math.isfinite(t) for t in (a,b)) and a<=b
            except (ValueError,TypeError,OverflowError):
                valid=False
            if not valid:
                raise ToolFeedbackError('Supply an ordered pair of finite source seconds in window_s.')
            if phase:
                lo,hi=intervals[phase]
                if not lo-1e-9<=a<=b<=hi+1e-9:
                    raise ToolFeedbackError(f'{phase} covers [{lo}, {hi}] s, not {w}. Use its exact bounds or omit phase_id for a fully covered window.')
                result.append(q)
                continue
            seals=receipt.get('input_sha256') or {}
            if (receipt.get('full_source_coverage') is not True or receipt.get('independently_replayed') is not False
                    or receipt.get('scope')!='full_control_draft_diagnostic'
                    or any(seals.get(name)!=expected[bound[k].removeprefix('/inputs/')]
                           for k,name in [('protocol','protocol.json'),('response','DRAFT_RESPONSE.npz')])):
                raise ToolFeedbackError('Use one complete receipt-bound draft to resolve an unlabelled source window.')
            pieces=[(p,max(a,lo),min(b,hi)) for p,lo,hi in spans
                    if (lo<=a<=hi if a==b else max(a,lo)<min(b,hi))]
            if (not pieces or pieces[0][1]!=a or pieces[-1][2]!=b or (a==b and len(pieces)!=1)
                    or any(u[2]!=v[1] for u,v in zip(pieces,pieces[1:]))):
                raise ToolFeedbackError(f'No unique gap-free source coverage for {w}. Specify each covered phase and its window.')
            for p,start,end in pieces:
                lo,hi=intervals[p]
                for obj in (q['object_id'],q.get('relative_to')):
                    if obj is None:continue
                    samples=[item.get('sample_time_s') for item in covered.get(p,[]) if item.get('object_id')==obj]
                    if (len(samples)!=1 or not samples[0] or len(samples[0])!=2
                            or not lo<=samples[0][0]<=samples[0][1]<=hi):
                        raise ToolFeedbackError(f'No matching draft evidence for {obj} within {p} [{lo}, {hi}].')
                result.append(dict(q,phase_id=p,window_s=[start,end]))
        return result

    def resolve_draft_method(self, request, handles, phase_id, *, inputs=None):
        scope, operation = request['scope'], request.get('operation')
        if scope not in ('current','retained') or operation not in ('draft_windows','grip_path_draft'):
            raise ToolFeedbackError('Choose scope=current or retained and operation=draft_windows or grip_path_draft.')
        inputs = self.named_inputs() if inputs is None else inputs
        if operation == 'draft_windows':
            invocation = self.draft_response(scope, inputs)
            allowed = {'queries'}
            if 'queries' not in request:
                request,phase_id=self.transition_request(request,phase_id)
        else:
            invocation = self.transition_inputs(scope,operation,request,inputs)
            allowed = {'object_id','window_s','sides','queries','preserve_through_s'}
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
        if operation=='draft_windows':
            request['queries']=self.draft_query_phases(request['queries'],bound,inputs,expected)
        return dict(bound, **{key:request[key] for key in allowed if key in request}), handles, expected

    @staticmethod
    def draft_method_call(scope, arguments):
        request = arguments['request']
        return dict(tool='run_case_skill', arguments=dict(
            name=arguments['name'], input_handles=[], reason=arguments['reason'],
            request=dict(scope=scope, operation=request['operation'],
                         **{k:request[k] for k in ('reference_version','execution_receipt_sha256') if k in request})))

    def current_draft_grip(self):
        return self.draft_grip('current')

    def draft_grip(self, scope, *, inputs=None):
        """Address a current or retained diagnostic through its own declared inputs."""
        inputs = self.named_inputs() if inputs is None else inputs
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
                    readback='Use report.json in this job. Only wait on it if still running.',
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
                    fill=dict(queries='Use object_id + window_s or queries=[{object_id,window_s,relative_to?,sides?}]. '
                                      'Omitted phases split at verified source boundaries. An explicit phase_id constrains the whole window.'),
                    readback='Use report.json in this job. Only wait on it if still running. No new integration.',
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
            if name in ('run_case_command','poll_case_command'):
                from .library_policy import JOB_OUTPUT
                description+=JOB_OUTPUT
            spec=obj(required)
            spec['properties'].update(optional or {})
            return Tool.from_callable(name,description,callback,spec,dict(type='object'))
        exact_inventory=getattr(self,'exact_inventory',self.resolve_input is not None)
        extra_inventory=' An exact known input_handle returns its record; a sealed history export stays mountable even when it is not in the ordinary inputs list.' if exact_inventory else ''
        exact_args={'input_handle':WORD} if exact_inventory else {}
        registered = [
            tool('read_case_workbench_method','Read how to author, execute and inspect case-local diagnostics and carry their results into the current stage.',self.method,{}),
            tool('inspect_case_workspace','List inputs with their exact handle (use with run_case_command) and mount_path (use in the command). '+
                 ('Use the exact path in argv. List additional dependencies only if absent from argv.' if control_outputs else
                  'Copy the exact handle and mount_path pair shown for the current model.')+extra_inventory,self.inventory,{},exact_args),
            tool('write_case_file','Write or edit source code, data or notes in the case workspace.',self.write,
                 dict(path=path,text=text)),
            tool('read_case_file','Read a page of a case script, report or result. For a job use its read_source or editable_source.path. An argv slot contains argument text and can be an input path. Read a single script by workbench:ID or task-code:ID. Append /script for multiple files.',self.read_file,dict(path=path),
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
