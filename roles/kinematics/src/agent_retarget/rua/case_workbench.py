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
from .program import Tool, ToolFeedbackError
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


def registered_reference(request):
    # Only this stage can register the conventional output, before execution.
    return (request.get('optional_kinematic_reference') is True
            and {'compiled_reference.npz','compiled_model.mjb'}<=request.get('inputs',{}).keys()
            and 'reference.npz' not in request.get('declared_outputs',()))


def emitted_reference(request, result):
    if (registered_reference(request) and result.get('status')=='completed'
            and result.get('exit_code')==0
            and 'reference.npz' in (result.get('artifact_sha256') or {})):
        return dict(request,declared_outputs=[*request.get('declared_outputs',()),'reference.npz'])
    return request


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
    if status == 'completed':
        names=list(request.get('declared_outputs',()))
        standard=folder/'artifacts'/'reference.npz'
        if registered_reference(request) and os.path.lexists(standard):
            if standard.is_symlink() or not standard.is_file() or standard.resolve()!=standard:
                status,problem='missing_result','Expected a regular workbench reference.npz.'
            else:
                names.append('reference.npz')
        for name in names:
            try:
                candidate = relative_path(folder/'artifacts',name)
                if not candidate.is_file():
                    raise OSError
                artifacts[name] = file_hash(candidate)
            except (ValueError, OSError):
                status, problem = 'missing_result', f'Command did not produce declared result {name}.'
                break
    result = dict(status=status,exit_code=exit_code,elapsed_s=time.monotonic()-start,error=problem)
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
                  'compiled_INITIALIZATION.npz','compiled_BINDINGS.json','task_card.json')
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
        # Build command arguments only from the already verified role manifest.
        bindings={}
        def bind(role, pid, version, names):
            handles=[name for name in names if name in inputs]
            if not handles:return
            paths={}
            for name in handles:
                for suffix,key in (('model.mjb','model'),('execution.npz','execution'),('response.npz','response'),
                                   ('protocol.json','protocol'),('EXECUTION.json','receipt'),('reference.npz','reference')):
                    if name.endswith(suffix):paths[key]='/inputs/'+name
            bindings[role]=dict(preflight_id=pid,reference_version=version,input_handles=handles,paths=paths)
        bind('draft',selection['current_preflight'],selection['current_reference_version'],
             ('compiled_model.mjb','compiled_reference.npz',*drafts) if 'draft_execution.npz' in inputs else ())
        if historical:
            bind('retained_draft',historical['preflight_id'],historical['reference_version'],historical['handles'])
        for role,val in actual.items():
            bind('actual.'+role,val['preflight_id'],val['reference_version'],[h['handle'] for h in val['inputs']])
        return dict(bindings=bindings,reference=[mount(name) for name in stable if name in inputs],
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

    def inventory(self, scope='all', query=None, input_handle=None):
        inputs=self.inputs() if input_handle is None else self._inventory_input(input_handle)
        if input_handle is not None:scope,query='all',None
        full=scope=='all'
        if scope not in ('overview','all','match'):
            raise ToolFeedbackError('Choose overview, all, or match.')
        if query is not None:
            chosen={name for name in inputs if query.casefold() in name.casefold()}
        elif scope=='match':
            chosen=set()
        elif full:
            chosen=set(inputs)
        else:
            # Keep every handle visible without hashing or inflating a full row per artifact.
            chosen=set(k for k in inputs if k in ('compiled_model.mjb','compiled_reference.npz',
                'compiled_INITIALIZATION.npz','compiled_BINDINGS.json','model.mjb','reference.npz',
                'INITIALIZATION.npz','BINDINGS.json','task_card.json','case_replay_selection.json'))
            if 'case_replay_selection.json' not in inputs:
                chosen=set(inputs) if len(inputs)<=24 else chosen
        measurements = []
        for key, (path, evidence) in inputs.items():
            if key not in chosen:
                row=dict(handle=key,mount_path='/inputs/'+key)
                if evidence is not None:row['sha256']=evidence.get('sha256')
                measurements.append(row)
                continue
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
        exported=self._history_inventory(inputs,query)
        measurements.extend(exported.get('history_exports',()))
        native = self.native_mounts(inputs)
        if native is not None and self.tool_names is not None and 'run_case_skill' in self.tool_names():
            native['available_methods'] = [
                method for scope in ('current', 'retained')
                for method in (self.draft_grip(scope, inputs=inputs), self.draft_response(scope, inputs))
                if method is not None
            ]
            native['method_catalog'] = 'read_operation_method'
        return dict(inputs=measurements,**exported,input_catalogue=dict(scope=scope,query=query,registered_count=len(measurements),
                       detailed_count=len(chosen)+len(exported.get("history_exports",())),details_call={'tool':'inspect_case_workspace','arguments':{'scope':'match','query':'exact handle'}},
                       note='Every registered name remains executable. Details are loaded on demand.'),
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
    def _submitted_input_slots(request):
        return [dict(handle=arg.removeprefix('/inputs/'), argv_slot=i)
                for i,arg in enumerate(request['argv']) if isinstance(arg,str) and arg.startswith('/inputs/')
                and arg.removeprefix('/inputs/') in request['inputs']]

    def read_file(self, path, start_line=1, lines=80, job=None, start_column=0, expected_sha256=None):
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
            if slot!=inline_python_source_index(request['argv']):
                refs=self._submitted_reads(request,job)
                note=(' Read the submitted files with read_case_file using '+json.dumps(refs,separators=(',',':'))) if refs else ''
                raise ToolFeedbackError('Only the submitted inline Python source is available at this path.'+note)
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
            mounts = self._submitted_input_slots(request)
            if slot==inline_python_source_index(request['argv']) and mounts and start_line==1 and start_column==0:
                page['submitted_input_slots'] = mounts
            elif mount := next((item for item in mounts if item['argv_slot']==slot),None):
                page['submitted_input'] = dict(mount,sha256=request['inputs'][mount['handle']]['sha256'])
            return page
        # The inventory exposes an exact handle and a mount path. Both are
        # accepted for immutable text, without guessing or shadowing local code.
        if job is None and NAME.fullmatch(path) and not (self.work/path).is_file():
            from .history_index import HANDLE
            if path in self.named_inputs() or (self.resolve_input and HANDLE.fullmatch(path)):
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
                from .history_index import HANDLE
                if HANDLE.fullmatch(handle):
                    receipt=self.resolve_input(handle)
                    if receipt:target,binding=Path(receipt['path']),dict(sha256=receipt['sha256'])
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
            if job:raise ToolFeedbackError('Choose a published method script or a submitted job, not both.')
            from .workbench_learning import published_code
            scripts,digests=published_code(path,require_script=True)
            name=next(iter(scripts));target=scripts[name];bound=digests[name]
        elif path.startswith('/code/'):
            if not job:
                raise ToolFeedbackError('Supply the job handle to read its submitted source snapshot.')
            name = path.removeprefix('/code/')
            request,scripts=self.submitted_command_code(job)
            if name not in scripts:
                raise ToolFeedbackError('Use a source filename from the command receipt.')
            target = scripts[name]
            bound = request['code'][name]['sha256']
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

    def job_status(self, folder):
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
        return data['status']

    def mount_artifact(self, job, path, expected_sha256=None, sha256=None, reason=None):
        """Mount an existing same-role result in later jobs without serializing its contents."""
        path=output_name(path)
        if sha256 is not None:
            if expected_sha256 is not None and expected_sha256!=sha256:
                raise ToolFeedbackError('Conflicting artifact digests.')
            expected_sha256=sha256
        folder = self.job(job)
        if self.job_status(folder) != 'completed':
            raise ToolFeedbackError('Use a successful completed command from this case and role.')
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

    def _refresh_recovery_job(self, request):
        row=self._recovery_index[request]
        sealed=(request.parent/'RESULT.json').is_file()
        status=self.job_status(request.parent)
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
        for request in ordered:
            status=self._recovery_index[request]['status']
            rows=pending if status=='running' else recent
            if len(rows)<6:
                # Recheck the visible entries and read their original requests.
                status=self._refresh_recovery_job(request)
                rows=pending if status=='running' else recent
                if len(rows)<6:
                    entry=json.loads(request.read_text())
                    job=request.parent.name
                    row=dict(job=job,status=status,phase_id=entry.get('phase_id'),
                             reason=entry['reason'],request_sha256=file_hash(request))
                    if status=='failed' and not recent:
                        if (i:=inline_python_source_index(entry.get('argv',()))) is not None:
                            row['read_source']=dict(job=job,path=f'/job/argv/{i}',expected_sha256=hashlib.sha256(entry['argv'][i].encode()).hexdigest())
                    pick=entry.get('kinematic_candidate')
                    if isinstance(pick,str) and re.fullmatch(r'parent|[0-9a-f]{64}',pick):
                        row['candidate_id']=pick
                    if status!='running' and not recent:
                        row.update(self._submitted_reads(entry,job))
                    rows.append(row)
            if len(pending)==len(recent)==6:break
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

    def available_script_inputs(self, argv, scripts):
        available=self.named_inputs()
        return {key for key in self.script_input_names(argv,scripts) if key in available}

    def run(self, argv, input_handles, code_files, timeout_s=300, reason='', wait_s=0, phase_id=None,
            expected_input_digests=None, declared_outputs=()):
        scripts={}; expected_code={}; shared={}
        for name in code_files:
            if name.startswith(('workbench:','task-code:')):
                from .workbench_learning import published_code
                from .library_jobs import provenance
                paths,digests=published_code(name)
                for key,path in paths.items():
                    if key in scripts and scripts[key]!=path:raise ToolFeedbackError('Choose distinct script mount names.')
                    scripts[key]=path;expected_code[key]=digests[key];shared[key]=provenance(name,key,digests[key])
                continue
            path=relative_path(self.work,name)
            if not path.is_file():raise ToolFeedbackError('Write the selected case-local script before launching it')
            if name in scripts and scripts[name]!=path:raise ToolFeedbackError('Choose distinct script mount names.')
            scripts[name]=path
        # Released Prelude checks advertised as /project/... are ordinary
        # executable workbench code too. Snapshot the exact released script
        # and its sibling Python modules, so existing reviewed_command verifies
        # their provenance with the same contract (no extra Agent action).
        prefix='/project/library/prelude_methods/'
        if len(argv)>=2 and argv[0]=='python' and argv[1].startswith(prefix):
            runtime=Path(__file__).resolve().parents[3]
            target=relative_path(runtime/'library/prelude_methods',argv[1].removeprefix(prefix))
            manifest=json.loads((runtime/'RELEASE_MANIFEST.json').read_bytes())['files']
            if target.suffix!='.py' or not target.is_file():
                raise ToolFeedbackError('Use the exact released executable from the method card.')
            for path in sorted(target.parent.glob('*.py')):
                key=path.name;sha=file_hash(path)
                if manifest.get(str(path.relative_to(runtime)),{}).get('sha256')!=sha:
                    raise ToolFeedbackError('The released method code changed.')
                if key in scripts and scripts[key]!=path:
                    raise ToolFeedbackError('Choose distinct script mount names.')
                scripts[key]=path;expected_code[key]=sha
            argv=list(argv);argv[1]='/code/'+target.name
        if shared:
            explicit={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
            from .library_jobs import command_sources
            scripts=command_sources(argv,scripts,shared,explicit=code_files)
            input_handles=list(dict.fromkeys([*input_handles,*sorted(explicit)]))
        return self.launch(argv,input_handles,scripts,reason,timeout_s,wait_s,phase_id,
                           expected_input_digests=expected_input_digests, declared_outputs=declared_outputs,
                           expected_code_digests=expected_code,shared_code=shared)

    @staticmethod
    def _job_origin(row):
        keys=('origin_job','origin_artifact','origin_request_sha256','origin_result_sha256')
        if row and all(row.get(k)for k in keys):
            return {k:row[k] for k in keys}
        return {}

    def run_kinematic(self, argv=None, input_handles=None, code_files=None, timeout_s=300,
                      reason='', wait_s=0, phase_id=None, expected_input_digests=None,
                      declared_outputs=(), candidate_id=None, reuse_job=None, input_updates=None):
        """Use the existing command runner with the chosen guide and its matched reset."""
        shared={}
        if reuse_job is None and candidate_id is None:
            if input_updates or argv is None:
                raise ToolFeedbackError('Choose a command, or a retained job to update.')
            return self.run(argv, input_handles or [], code_files or [], timeout_s, reason,
                            wait_s, phase_id, expected_input_digests, declared_outputs)
        if reuse_job:
            if argv is not None or input_handles is not None or code_files is not None:
                raise ToolFeedbackError('Use input_updates and candidate_id with the retained command.')
            request, scripts = self.submitted_command_code(reuse_job)
            shared=dict(request.get('shared_code') or {})
            if self.job_status(self.job(reuse_job)) == 'running':
                raise ToolFeedbackError('Wait for the original job before reusing it.')
            argv = request['argv']
            declared_outputs = request.get('declared_outputs', ())
            phase_id = phase_id or request.get('phase_id')
            inputs = {name: {'path': str(relative_path(self.job(reuse_job)/'inputs', name)),
                             'sha256': row['sha256'], **self._job_origin(row)}
                      for name, row in request['inputs'].items()}
            code_digests = {name: row['sha256'] for name, row in request['code'].items()}
        else:
            if input_updates or argv is None:
                raise ToolFeedbackError('Use input_updates with a retained job, or provide a new command.')
            if any(name.startswith(('workbench:','task-code:')) for name in (code_files or ())):
                from .workbench_learning import published_code
                from .library_jobs import provenance
            scripts, code_digests = {}, {}
            for name in code_files or ():
                if name.startswith(('workbench:','task-code:')):
                    code, hashes = published_code(name)
                    shared.update({key:provenance(name,key,hashes[key]) for key in code})
                else:
                    code, hashes = {name: relative_path(self.work, name)}, {}
                if scripts.keys() & code.keys() or not all(path.is_file() for path in code.values()):
                    raise ToolFeedbackError('Choose distinct existing case or shared scripts.')
                scripts.update(code)
                code_digests.update(hashes)
            inputs = {}
        if shared and (not reuse_job or request.get('execution_code')):
            from .library_jobs import command_sources
            scripts=command_sources(argv,scripts,shared,explicit=code_files)
        bundle = self.kinematic_inputs(candidate_id) if candidate_id is not None else {}
        if bundle:
            old_names = {name for name in inputs if name.startswith('kinematic_')}
            if old_names:
                raise ToolFeedbackError('This program pins an addressed guide. Use the compiled_* mount names for a replaceable candidate.')
            inputs.update(bundle)
        for name, handle in (input_updates or {}).items():
            if name not in inputs:
                bound=set(self.kinematic_inputs('parent'))|{'task_card.json'}
                choices=[item for item in self._submitted_input_slots(request)
                         if item['handle'] not in bound and not item['handle'].startswith('kinematic_')]
                raise ToolFeedbackError(f'Job {reuse_job} has no old input {name!r}. Its unprotected input arguments are {choices}. '
                                        'Use their saved handle with input_updates. For the compiled guide use candidate_id.')
            if name.startswith('kinematic_') or name in self.kinematic_inputs('parent'):
                raise ToolFeedbackError('Use candidate_id for compiled inputs and input_updates for other retained mounts.')
            if isinstance(handle, str):
                handle = handle.removeprefix('/inputs/')
            if handle == 'task_card.json' or name == 'task_card.json':
                raise ToolFeedbackError('The source task card is fixed for the kinematic role.')
            found = self.named_inputs().get(handle)
            if found is None and self.resolve_input:
                item = self.resolve_input(handle)
                if item:
                    found = (Path(item['path']), item)
            if found is None:
                raise ToolFeedbackError('Choose an existing attested input handle.')
            path, evidence = found
            inputs[name] = {'path': str(path), 'sha256': evidence['sha256'] if evidence else file_hash(path), **self._job_origin(evidence)}
        return self.launch(argv, [*(input_handles or ()), *inputs], scripts, reason, timeout_s, wait_s, phase_id,
                           expected_input_digests=expected_input_digests, expected_code_digests=code_digests,
                           declared_outputs=declared_outputs, bound_role_inputs=inputs, shared_code=shared,
                           reused_job=reuse_job, kinematic_candidate=candidate_id if candidate_id is not None else (request.get('kinematic_candidate') if reuse_job else None))

    def submitted_command_code(self, job):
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
        if any(file_hash(path)!=request['code'][name]['sha256'] for name,path in scripts.items()):
            raise ToolFeedbackError('Saved method code changed; rerun a fresh check and bind its receipt')
        return request,scripts,dict(job=job,request_sha256=file_hash(folder/'REQUEST.json'),
                                   result_sha256=file_hash(result),code=request['code'])

    def method_reuse_call(self, name, receipt, version=None):
        request, _, current = self.reviewed_command(receipt['job'])
        if current != receipt:
            raise ToolFeedbackError('The saved command differs from the method receipt')
        handles=list(request['inputs'])
        return dict(tool='run_case_skill',
            arguments=dict(name=name,input_handles=[],reason='Repeat the saved calculation on the current case inputs',version=version),
            saved_input_handles=handles, saved_command_arguments=len(request['argv']),
            use='Use input_handles=[] with no argv to reuse the exact saved input names and command. Select explicit current handles and argv to adapt the method.')
    def reuse_method(self, receipt, input_handles, reason, argv=None, phase_id=None):
        request,scripts,current=self.reviewed_command(receipt['job'])
        if current!=receipt:
            raise ToolFeedbackError('The saved command differs from the method receipt')
        if argv is None and not input_handles:
            input_handles=list(request['inputs'])
        return self.launch(request['argv'] if argv is None else argv,input_handles,scripts,reason,
                           request['timeout_s'],0,phase_id,declared_outputs=request.get('declared_outputs', ()))

    @staticmethod
    def script_contract(argv, scripts, *, companions=None):
        """Discover literal input paths and source-specific bindings without executing a script."""
        if _python_position(argv) is None:
            return dict(inputs=[],source_literals=[],dynamic_inputs=False)
        sources=(scripts.inspected[:] if hasattr(scripts,'inspected') else
                 [path.read_bytes() for path in scripts.values() if path.suffix=='.py'])
        if (index:=inline_python_source_index(argv)) is not None:sources.append(argv[index])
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
                if companions is not None:
                    if (isinstance(node,ast.ImportFrom) and (node.module or '').split('.')[-1]=='kinematic_contact_evidence'
                            and any(alias.name in ('sample_source_clock','*') for alias in node.names)
                            or isinstance(node,ast.Attribute) and node.attr=='sample_source_clock'):
                        companions.update(('compiled_model.mjb','compiled_reference.npz','compiled_BINDINGS.json',
                                           'compiled_ASSETS.json','source_motion.npz'))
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

        if ('draft_actual_execution.npz' in handles or 'draft_actual_execution.npz' in script_inputs) and 'draft_execution.npz' in available:
            mount_alias('draft_actual_execution.npz','draft_execution.npz')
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
               *, expected_input_digests=None, reserved_job=None, work_directory=None, declared_outputs=(), expected_code_digests=None, shared_code=None,
               bound_role_inputs=None, reused_job=None, kinematic_candidate=None):
        if not reason.strip():
            raise ToolFeedbackError('State the question, calculation or trial this command will address')
        declared_outputs=list(dict.fromkeys(output_name(name) for name in declared_outputs))
        if not argv or not argv[0].strip():
            raise ToolFeedbackError('Specify the executable as the first argument.')
        if any('\0' in arg for arg in argv) or sum(len(arg.encode())+1 for arg in argv) > 128_000:
            raise ToolFeedbackError('Command arguments must be NUL-free and total at most 128000 bytes. '
                                    'Put larger input in a case file and pass its mounted path.')
        available=self.named_inputs()
        if bound_role_inputs:
            available.update({name:(Path(row["path"]), {"sha256":row["sha256"], **self._job_origin(row)})
                              for name,row in bound_role_inputs.items()})
        input_handles=list(dict.fromkeys(name.removeprefix('/inputs/') for name in input_handles))
        companions=set() if (getattr(self,'kinematic_inputs',None) and
                       os.getenv('DEX_RUA_KINEMATIC_LIBRARY')=='strong') else None
        literals=set(self.script_contract(argv,scripts,companions=companions)['inputs'])
        if shared_code and not bound_role_inputs and not reused_job:
            input_handles=list(dict.fromkeys([*input_handles,*sorted({key for key in literals if key in available})]))
        if companions and not input_handles:
            input_handles=sorted({key for key in literals if key in available} if shared_code else literals)
        if companions and not any(n.startswith('kinematic_') for n in input_handles):
            # Ordinary Python imports of the same verified sampler need the same
            # clock and object registry as run_case_skill. Only follow an already
            # selected model + guide pair. An explicitly staged candidate wins.
            selected=set(input_handles)|literals
            pair={'compiled_model.mjb','compiled_reference.npz'}
            pinned=bound_role_inputs or {}
            if pair<=selected and pair<=available.keys() and companions-set(input_handles):
                if companions<=pinned.keys():
                    input_handles.extend(sorted(companions-set(input_handles)))
                else:
                    candidate=kinematic_candidate or 'parent'
                    bundle=self.kinematic_inputs(candidate)
                    def same(key):
                        path,meta=available[key]
                        return key in bundle and bundle[key]['sha256']==((meta or {}).get('sha256') or file_hash(path))
                    if all(same(n) for n in companions & available.keys()):
                        for n in sorted((companions-set(input_handles)) & bundle.keys()):
                            entry=bundle[n]
                            available[n]=(Path(entry['path']),dict(sha256=entry['sha256']))
                            input_handles.append(n)
                        if companions<=bundle.keys():kinematic_candidate=candidate
                    elif reused_job or kinematic_candidate:
                        raise ToolFeedbackError('The sampler and guide must share a candidate. Select the intended candidate_id.')
        # Empty mount list is a convenience for concrete paths in a submitted program.
        # Dynamic file access remains an explicit choice of the owner.
        if not input_handles:
            input_handles=sorted({key for key in literals if key in available} if shared_code else literals)
        native = 'case_replay_selection.json' in available
        if native:
            aliases_used = self.replay_mounts(available, input_handles,
                                             script_inputs=literals)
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
        if ('parent_compiled_reference.npz' in input_handles and not native and
                'parent_compiled_reference.npz' not in available and getattr(self,'kinematic_inputs',None)):
            # Some retained owners lack this alias. Ask the verified original parent,
            # never the currently selected modified candidate.
            parent=self.kinematic_inputs('parent').get('compiled_reference.npz')
            if parent and parent.get('sha256'):
                available['parent_compiled_reference.npz']=(Path(parent['path']), {'sha256':parent['sha256']})
        if isinstance(available,_NamedInputs):available.select(input_handles)
        if self.resolve_input:
            for name in set(input_handles) - available.keys():
                row = self.resolve_input(name)
                if row is not None:
                    available[name] = (Path(row['path']), {'sha256': row['sha256']})
        for name in input_handles:
            if name in available or Path(name).suffix:
                continue
            candidates=[key for key in available if Path(key).stem==name]
            if len(candidates)==1:
                canonical=candidates[0]
                available[name]=available[canonical]
                aliases_used[name]=canonical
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
                    boundary = (f' Verified roles: {catalog["bindings"]}. Use paths and input_handles only for the intended preflight. '
                                'No draft is silently replaced with another version.')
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
                if (evidence := available.get(name, (None, None))[1]) is not None:
                    for field in ('evidence_handle', 'observation', 'origin_job', 'origin_artifact',
                                  'origin_request_sha256', 'origin_result_sha256'):
                        if field in evidence:
                            record[field] = evidence[field]
            request=dict(argv=argv,**bindings,timeout_s=timeout_s,source_root=str(code_root),
                         reason=reason,work=str(work_directory or self.work),phase_id=phase_id)
            if aliases_used:
                request['input_aliases'] = aliases_used
            if declared_outputs:
                request['declared_outputs'] = list(declared_outputs)
            if shared_code:request['shared_code']=shared_code
            if hasattr(scripts,'pinned'):
                if scripts.pinned!={n:v['sha256']for n,v in request['code'].items()}:
                    raise ToolFeedbackError('The selected code changed before input binding. Refresh its source.')
                request['execution_code']=scripts.active
            if reused_job:request['reused_job']=reused_job
            if kinematic_candidate is not None:request['kinematic_candidate']=kinematic_candidate
            if (getattr(self,'kinematic_continuation',False) and hasattr(self,'kinematic_inputs')
                    and {'compiled_reference.npz','compiled_model.mjb'}<=request['inputs'].keys()
                    and 'reference.npz' not in declared_outputs):
                request['optional_kinematic_reference']=True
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
        from .workbench_input_store import bound_source_digest
        signature=bound_source_digest(self.root/'input_cache',source,expected,lambda p:stable_digest(p,expected,file_hash,before))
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
        from .workbench_input_store import mount_content
        return mount_content(self.root/'input_cache',source,target,signature)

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
        requested=job
        try:
            folder=self.job(job)
        except ToolFeedbackError:
            known={}
            for base in [self.jobs,*[p/'jobs' for p in self.prior_workbenches()]]:
                if base.is_dir():
                    for p in base.iterdir():
                        if re.fullmatch('[a-f0-9]{24}',p.name) and (p/'REQUEST.json').is_file():
                            if base==self.jobs or (p/'RESULT.json').is_file():known.setdefault(p.name,p)
            matches=[h for h in known if len(requested)>=12 and h.startswith(requested)]
            if len(matches)==1:
                job=matches[0];folder=known[job]
            else:
                recent=sorted(known,key=lambda h:known[h].stat().st_mtime,reverse=True)[:8]
                return dict(status='unknown_job_handle',requested_job=requested,
                            available_jobs=[dict(job=h,status=self.job_status(known[h]),
                                poll=dict(tool='poll_case_command',arguments=dict(job=h))) for h in recent])
        result=folder/'RESULT.json'
        deadline=time.monotonic()+wait_s
        while not result.is_file() and time.monotonic()<deadline:
            time.sleep(.1)
        if not result.is_file():
            status = self.job_status(folder)
            response = dict(job=job, status=status, **self.command_output(folder, job))
            if requested!=job:response['requested_job']=requested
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
        if sealed := data.get('artifact_sha256'):
            result['sealed_artifacts'] = [dict(job=job,path=path,sha256=signature)
                                          for path,signature in sealed.items()]
        if request.get('reused_job'):result['reused_job']=request['reused_job']
        if hasattr(self, 'kinematic_inputs'):
            if request.get('kinematic_candidate') is not None:
                result['kinematic_candidate']=request['kinematic_candidate']
            if (data.get('status')=='completed' and data.get('exit_code')==0
                    and 'reference.npz' in data.get('artifact_sha256', {})
                    and 'reference.npz' in emitted_reference(request,data).get('declared_outputs', ())
                    and file_hash(relative_path(folder/'artifacts','reference.npz'))==data['artifact_sha256']['reference.npz']):
                result['stage_arguments']=dict(job=job,artifact='reference.npz')
            if getattr(self, 'kinematic_continuation', False):
                result['continue_arguments']=dict(reuse_job=job, reason='Continue the retained calculation.')
        result.update(command_output)
        if requested!=job:result['requested_job']=requested
        if data['status'] == 'failed':
            result['input_mount_paths'] = {name: '/inputs/' + name for name, record in request['inputs'].items()
                                           if not isinstance(record, dict) or not record.get('contact_archive_member')}
            error = _command_exception(tail)
            if error:
                locations = re.findall(r'File "(/code/[^"\n]+|<string>)", line (\d+)', tail)
                result['script_error'] = dict(type=error[1], message=(error[2] or '')[:500])
                if locations:
                    source, line = locations[-1]
                    result['script_error'].update(source=source, line=int(line))
                result['script_error'].update(self._submitted_reads(request,job,source if locations else None))
                if 'read_source' not in result['script_error'] and (i:=inline_python_source_index(request.get('argv',()))) is not None:
                    result['script_error']['read_source']=dict(path=f'/job/argv/{i}',job=job,expected_sha256=hashlib.sha256(request['argv'][i].encode()).hexdigest())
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
        if os.environ.get('DEX_RUA_KINEMATIC_LIBRARY') in ('strong','weak'):
            mounted=Path('library/skills/kinematic-workbench');visible=Path('/project')/mounted
            script='kinematic_workbench.py'
            return [dict(name='kinematic-workbench',when='Whole-window actual geometry sweep or construct an object-local wrist/finger trajectory with the existing grasp reference IK.',
                         guide=str(visible/'SKILL.md'),invocation=str(visible/'SKILL.md'),
                         scripts={script:dict(path=str(visible/'scripts'/script),sha256=file_hash(source/mounted/'scripts'/script))},
                         read_details_argv=['cat',str(visible/'SKILL.md')],
                         run_argv=['python',str(visible/'scripts'/script),'/code/request.json','/result'],
                         readback='Read report.json. For construct, use stage_kinematic_candidate(job, artifact="reference.npz").')]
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

    def _grasp_slots(self):
        """Only the same source adapter that furnished the mounted motion may supply the role clock."""
        return getattr(getattr(self,'kinematic_inputs',None),'source_grasp_roles',None)

    @staticmethod
    def kinematic_action_shape(sid,hand,anchor):
        return dict(stage_id=sid,hand=hand,anchor_object_id=anchor,
                    precontact_lead_s=0.,release_tail_s=0.,wrist_offset_local_m=[0.,0.,0.],
                    wrist_rotation_local_deg=[0.,0.,0.],
                    finger_bias_rad=dict.fromkeys(('thumb','index','middle','ring','pinky'),0.))

    def kinematic_construct(self):
        src = self._grasp_slots()
        roles = []
        if src is not None:
            for i, stage in enumerate(src['stages']):
                for hand, side in (('left','lh'),('right','rh')):
                    times = stage['role_intervals_source_s'][hand]
                    ids = stage['annotation']['obj_list_'+side]
                    if ids and times:
                        roles.append([f'stage_{i:03d}',hand,*times,ids])
        if not roles:
            return dict(available=False, use='No bound hand interaction with a tracked anchor. Use hand-only workbench edits or clearance. An explicit stages array and recipe remain available with an unbound legacy adapter.')
        sid, hand, _, _, ids = roles[0]
        item=self.kinematic_action_shape(sid,hand,ids[0])
        return dict(tool='run_case_skill',arguments_to_complete=dict(name='installed:kinematic-workbench',
            input_handles=[],request=dict(operation='construct',recipe=[item]),
            reason='Local hand correction on the selected reference',wait_s=10),
            roles=roles,authority=src['authority'],
            edit='Shape only, zeros leave the proposal unset. Choose rows [stage_id,hand,start_s,end_s,anchors]. Set one action per selected stage/hand. Omit stages. Default is your current reference. Set candidate_id for a specific version. Use returned stage_arguments on success.')

    def _bound_grasp_request(self, request):
        from agent_retarget.retarget.grasp_reference import validate_grasp_recipe
        src=self._grasp_slots()
        supplied=request.get('stages')
        recipe=request.get('recipe')
        def feedback(why):
            card=self.kinematic_construct()
            rows=card.get('roles',())
            if rows:
                action=card['arguments_to_complete']['request']['recipe'][0]
                msg=('Omit stages. Set request.recipe to an array of edited actions. Example shape only '
                     +json.dumps([action],separators=(',',':'))+'. Valid [stage_id,hand,start_s,end_s,anchors] '
                     +json.dumps(rows[:3],separators=(',',':'))+'. See read_operation_method installed:kinematic-workbench for all roles.')
            else:
                msg=card['use']
            raise ToolFeedbackError('kinematic-workbench construct. '+why+'. '+msg)
        if not isinstance(recipe,list) or (not recipe and supplied is None):
            feedback('Use a nonempty recipe array, not a prose instruction')
        if 'stages' in request and not isinstance(supplied,list):
            feedback('A semantic phase label or text is not a stages array')
        authored=None if src is None else src['stages']
        if authored is None and supplied is None:
            feedback('The current adapter did not bind role intervals')
        if authored is not None:
            valid={f'stage_{i:03d}':s for i,s in enumerate(authored)}
        try:
            if supplied is not None:
                validate_grasp_recipe(recipe,supplied)
            if authored is not None:
                validate_grasp_recipe(recipe,authored)
                if supplied is not None:
                    prior={f'stage_{i:03d}':s for i,s in enumerate(supplied)}
                    for item in recipe:
                        k=item['stage_id'];side=item['hand']
                        if prior[k]['role_intervals_source_s'][side] != valid[k]['role_intervals_source_s'][side]:
                            raise ValueError('Selected hand interval differs from the source clock')
        except (KeyError,IndexError,AttributeError,TypeError,ValueError) as exc:
            feedback(str(exc)[:140])
        return dict(request,stages=authored if authored is not None else supplied)

    def run_installed_method(self, name, request, input_handles, reason, phase_id, wait_s=0):
        """Use released scripts with the same immutable job snapshots as local code."""
        selected = next((row for row in self.installed_methods() if row['name'] == name), None)
        if selected is None:
            raise ToolFeedbackError('Choose an installed method from read_operation_method or read_case_workbench_method.')
        if not isinstance(request, dict):
            raise ToolFeedbackError('Pass the method invocation JSON as request and select its current input handles.')
        expected = None
        binding = {}
        if name=='kinematic-workbench':
            if request.get('operation')=='construct':
                request=self._bound_grasp_request(request)
            elif request.get('operation')!='clearance':
                raise ToolFeedbackError('Set request.operation to clearance or construct. For construct edit the recipe array in kinematic_capabilities.construct.')
            request=dict(request)
            names={'reference':'compiled_reference.npz','model':'compiled_model.mjb','bindings':'compiled_BINDINGS.json'}
            explicit=[]
            mounted={n.removeprefix('/inputs/') for n in input_handles}
            ids=set()
            for field, default in names.items():
                raw=request.get(field,default)
                if not isinstance(raw,str) or not (key:=raw.removeprefix('/inputs/')) or '/' in key or key in ('.','..'):
                    raise ToolFeedbackError('Use an exact registered kinematic input filename or select a candidate_id.')
                if field in request:
                    request[field]=key
                if key!=default:
                    explicit.append((field,key))
                    if m:=re.fullmatch(r'kinematic_([0-9a-f]{64})_(.+)',key):
                        if m[2]!=default.removeprefix('compiled_'):
                            raise ToolFeedbackError('Kinematic input has the wrong role for '+field)
                        ids.add(m[1])
            if len(ids)>1 or (explicit and 'candidate_id' in request):
                raise ToolFeedbackError('Use a single candidate_id with automatic inputs, or the exact explicit input set.')
            if explicit and not ids:
                # Preserve the free explicit-handle interface, including registered custom mounts.
                if any(key not in mounted for field,key in explicit):
                    raise ToolFeedbackError('Mount the requested custom input by its exact handle, or use candidate_id for the installed reference and model.')
                input_handles=list(dict.fromkeys([*input_handles,*(request.get(k,v) for k,v in names.items())]))
            elif getattr(self,'kinematic_inputs',None):
                if ids and any(not key.startswith('kinematic_') for _, key in explicit):
                    raise ToolFeedbackError('Do not combine a named candidate with unrelated overrides.')
                candidate=request.pop('candidate_id', next(iter(ids),getattr(self.kinematic_inputs,'current_candidate','parent')))
                if not isinstance(candidate,str) or not candidate:
                    raise ToolFeedbackError('Choose one current candidate_id or parent.')
                if any(n.startswith('kinematic_') and not n.startswith('kinematic_'+candidate+'_') for n in mounted):
                    raise ToolFeedbackError('Input belongs to a different candidate. Use a single candidate_id.')
                chosen=self.kinematic_inputs(candidate)
                if not all(n in chosen for n in names.values()):
                    raise ToolFeedbackError('Need the selected candidate, its compiled model and BINDINGS.')
                bound={request.get(k,key):chosen[key] for k,key in names.items()}
                binding=dict(bound_role_inputs=bound,kinematic_candidate=candidate)
                input_handles=list(dict.fromkeys([*input_handles,*bound]))
                expected={k:v['sha256']for k,v in bound.items()}
            elif 'candidate_id' in request or ids:
                raise ToolFeedbackError('Use the current kinematic workbench for an addressed candidate.')
            else:
                input_handles=list(dict.fromkeys([*input_handles,*names.values()]))
        if name == 'review-native-transition' and 'scope' in request:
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
                              expected_input_digests=expected, **binding, declared_outputs=(('report.json','reference.npz') if name=='kinematic-workbench' and request.get('operation')=='construct' else (Path(runner[-1]).name,) if runner[-1] != '/result' else ('report.json',)))
        return dict(job, installed_method='installed:'+name, installed_script_sha256=script['sha256'])

    def resolve_draft_method(self, request, handles, phase_id):
        scope, operation = request['scope'], request.get('operation')
        if scope not in ('current','retained') or operation not in ('draft_windows','grip_path_draft'):
            raise ToolFeedbackError('Choose scope=current or retained and operation=draft_windows or grip_path_draft.')
        inputs = self.named_inputs()
        if operation == 'draft_windows':
            invocation = self.draft_response(scope, inputs)
            allowed = {'queries'}
            if 'queries' not in request:
                required = {'object_id','window_s'}
                if not phase_id or not required <= request.keys():
                    raise ToolFeedbackError('Supply queries, or phase_id with object_id and window_s.')
                query = {key:request[key] for key in ('object_id','window_s','relative_to','sides') if key in request}
                request = {key:value for key,value in request.items() if key not in query}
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
            request=dict(scope=scope, operation=request['operation'],
                         reference_version=request['reference_version'])))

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
        if self._grasp_slots() is not None:result['construct']=self.kinematic_construct()
        if self.tool_names is not None and 'operation_working_set' in self.tool_names():
            from .operation_workspace import shelf
            result['method_topics']=shelf(self.tool_names())
        details=guide.with_name('TOOL_METHODS.md')
        if details.is_file():
            visible=Path('/project/library/skills/operate-case-workbench')/details.name
            result['tool_methods']=dict(path=str(visible),read_details_argv=['cat',str(visible)])
        return result

    def tools(self, *, bind_digests=True, mount_artifacts=True, seal_outputs=True,
              command_argument_limit=16000, command_argument_minimum=0, catalogue_scope=True, mount_limit=None):
        items=lambda schema,maximum:dict(type='array',items=schema,maxItems=maximum)
        text=dict(type='string',maxLength=256000)
        path=dict(type='string',minLength=1,maxLength=400)
        argument=dict(type='string',minLength=command_argument_minimum,maxLength=command_argument_limit)
        job=dict(type='string',pattern='^[a-f0-9]{24}$')
        wait=dict(type='number',minimum=0,maximum=30)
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
            tool('inspect_case_workspace','List inputs with their exact handle (use with run_case_command) and mount_path (use in the command). '
                 'Copy the exact handle and mount_path pair shown for the current model. '
                 + ('Overview gives all registered names; scope=all gives complete metadata, scope=match with query opens selected handles.' if catalogue_scope else '')+extra_inventory,
                 (lambda scope='overview',query=None,input_handle=None:self.inventory(scope,query,input_handle)) if catalogue_scope else self.inventory,{},
                 dict(scope=dict(enum=['overview','all','match']),query=dict(type=['string','null']),**exact_args) if catalogue_scope else exact_args),
            tool('write_case_file','Write or edit source code, data or notes in the case workspace.',self.write,
                 dict(path=path,text=text)),
            tool('read_case_file','Read a page of a case script, report or result. Read a single script by workbench:ID or task-code:ID. Append /script for multiple files.',self.read_file,dict(path=path),
                 dict(start_line=dict(type='integer',minimum=1),lines=dict(type='integer',minimum=1,maximum=200),
                      start_column=dict(type='integer',minimum=0),
                      job=dict(type=['string','null'],pattern=job['pattern']),
                      **({'expected_sha256':dict(type='string',pattern='^[a-f0-9]{64}$')} if bind_digests else {}))),
            tool('run_case_command','Launch a local command with chosen immutable inputs and code. Mount published workbench:ID or workbench:ID/script in code_files and import directly from /code. Use real argv. For Python, use python /code/your_script.py and save artifacts under /result. Returns a persistent job handle.',
                 self.run,dict(argv=dict(type='array',items=argument,minItems=1,maxItems=128),
                     input_handles=(items(WORD,mount_limit) if mount_limit else dict(type='array',items=WORD)),code_files=items(path,24),
                     reason=dict(type='string',minLength=1,maxLength=1000)),
                 dict(timeout_s=dict(type='number',minimum=1,maximum=3600),wait_s=wait,
                      phase_id=dict(type=['string','null'],minLength=1,maxLength=120),
                      **({'declared_outputs': items(path,24)} if seal_outputs else {}),
                      **({'expected_input_digests': dict(type='object', **({'maxProperties':mount_limit} if mount_limit else {}),
                            additionalProperties=dict(type='string',pattern='^[a-f0-9]{64}$'))}
                         if bind_digests else {}))),
            tool('poll_case_command','Read the running or completed command status, bounded output and artifact names.',
                 self.poll,dict(job=dict(type='string',minLength=1,maxLength=128)),dict(wait_s=wait)),
            tool('observe_case_artifact','Queue an actual diagnostic image generated by a completed command. Compare it with permitted source/current-native observations for decisions.',
                 self.view,dict(job=job,path=path,reason=WORD)),
        ]
        if getattr(self, 'kinematic_continuation', False):
            command=next(item for item in registered if item.name=='run_case_command')
            args=command.arguments
            args['required']=['reason']
            args['properties'].update(
                candidate_id=dict(type='string',pattern='^(parent|[a-f0-9]{64})$'),
                reuse_job=job,
                input_updates=dict(type='object',maxProperties=16,additionalProperties=WORD))
            registered[registered.index(command)]=Tool.from_callable(
                command.name, command.description+' Choose candidate_id to mount the matching compiled model, reset, guide and bindings. Use reuse_job and a new candidate_id to keep the program and change that bundle. The runner seals reference.npz when present and returns stage_arguments.',self.run_kinematic,args,dict(type='object'))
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
                'Use mount_case_artifact(**job_result[\'sealed_artifacts\'][i]). Pass its handle in the next command. Current model/reference admission still applies.',
                self.mount_artifact, dict(job=job, path=path),
                dict(expected_sha256=dict(type='string',pattern='^[a-f0-9]{64}$'),
                     sha256=dict(type='string',pattern='^[a-f0-9]{64}$'),reason=dict(type='string'))))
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
