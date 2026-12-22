"""Adapter from immutable, successful job records to the existing sandbox.
No source is evaluated in the host. No historical artifact is an input to another owner.
"""
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from .program import ToolFeedbackError
from .case_workbench import file_hash, relative_path
from . import library_program as program_api
from .library_program import entry_sources
from . import task_experience as te
from . import workbench_learning as wl

ROLE='reference.native_operation'
HEX=r'[a-f0-9]{64}'
OBJECT=re.compile(r'(?<![0-9A-Za-z])(?:O[0-9]+@[0-9]+@[0-9]+|[OCS][0-9]{5})(?![0-9@A-Za-z])')
ADDRESSED=re.compile(r'^(preflight_([0-9a-f]{64})|probe_([0-9a-f]{20})_([0-9a-f]{64})|draft_([0-9a-f]{64}))_(.+)$')
SOURCE_MOUNT=re.compile(r'^(?:(?:job_artifact_|history_|image_|scene_|kinematic_|candidate_)[0-9a-f]{12,}|candidate_(?:native_(?:scene|physics)_[0-9a-f]{12,}|scene_[0-9]+|source_scene)_)')
def expect(ok,why):
    if not ok:raise ToolFeedbackError(why)

def inline(argv):
    from .case_workbench import inline_python_source_index
    return inline_python_source_index(argv)

def python_files(argv):
    i=inline(argv)
    if i is None:return {},argv
    raw=argv[i].encode()
    name='tested_'+te.digest(raw)[:20]+'.py'
    # Keep the exact invocation for execution, and expose an editable file for mounting.
    return {name:raw},[*argv[:i-1],'/code/'+name,*argv[i+1:]]

def homes(root=None):
    from .library_index import check_home
    if hasattr(te,'_read_roots'):items=te._read_roots(root)
    else:
        home=Path(root) if root else te.root_path()
        items=(home,) if home is not None else ()
    for home in items:check_home(home)
    return items

def exact(name):
    if not re.fullmatch(r'workbench:[A-Za-z0-9_-][A-Za-z0-9_.-]*',name):return None
    from .library_index import check_home
    if hasattr(wl,'project_skill_roots'):
        for p in wl.project_skill_roots():check_home(p.parent/'task-experiences')
        return wl.promotion_methods(exact=name).get(name)
    root=wl.project_skill_root()
    if root is None:return None
    check_home(root.parent/'task-experiences')
    folder=root/name.split(':')[1]
    if folder.is_symlink()or not (folder/'PROVENANCE.json').is_file():return None
    from .library_closeout import method_visible
    if not method_visible(root.parent/'task-experiences',name):return None
    val=json.loads((folder/'PROVENANCE.json').read_bytes())
    if val.get('schema')=='dex-workbench-skill-v1' and name=='workbench:'+str(val.get('id')):return folder,val
    return None

def load_code(name,root=None,*,_staging=False):
    match=re.fullmatch('task-code:([0-9a-f]{24})',name)
    expect(match,'Use the exact task-code ID.')
    for home in homes(root):
        path=home/'codes'/(match[1]+'.json')
        if path.is_file():
            row=te._read_record(path,'code',_staging=_staging)
            sr=row['original_receipt']
            if 'job' not in sr:
                job=row['job']
                expect(all(Path(sr[t]['path']).parts[-4:]==('workbench','jobs',job,t.upper()+'.json') for t in ('request','result')),
                    'Historical owner did not retain an identifiable Job.')
                sr=dict(job=job,request_sha256=sr['request']['sha256'],result_sha256=sr['result']['sha256'],code=row['code_digests'])
            expect(row['original_result']['status']=='completed' and sr['job']==row['job']
                   and sr.get('code',{})==row['code_digests'],'Task code does not match the successful source Job.')
            files={key:s.encode() for key,s in row['scripts'].items()}
            expect({k:te.digest(v)for k,v in files.items()}=={k:v['sha256']for k,v in row['code_digests'].items()},
                   'Task code differs from its job digest.')
            req=dict(row,code=row['code_digests'])
            if 'declared_outputs' not in req:
                req['declared_outputs']=list(row['original_result'].get('artifact_sha256',{}))
            side='source_stage' not in row
            if 'input_order' in row:
                order=row['input_order']
                expect(type(order)is list and len(order)==len(req['inputs']) and all(type(k)is str for k in order)
                       and set(order)==set(req['inputs']),'Declared input order differs from this code.')
                req['inputs']={k:req['inputs'][k]for k in order}
            else:
                # Optional archived request by content ID. No lookups under another case,
                # no executable interpretation of an output based on its filename.
                link=home/'code-bindings'/match[1]/'REQUEST.json'
                if link.is_file():
                    raw=link.read_bytes()
                    expect(te.digest(raw)==sr['request_sha256'],'The historical request digest differs.')
                    original=json.loads(raw)
                    expect(all(original.get(k)==req.get(k)for k in ('argv','inputs','code')),
                           'The archived job and retained inputs differ.')
                    # Reassemble in the order used for the original program, even
                    # when serializing the lookup record sorted its keys.
                    req['inputs']={k:req['inputs'][k]for k in original['inputs']}
                    # The actual original declaration is authoritative. A file
                    # discovered in the output tree was not necessarily declared.
                    req['declared_outputs']=original.get('declared_outputs') or []
                    req.update({k:original[k]for k in ('control_parent','control_output','declared_outputs','timeout_s','scene_handle','kinematic_candidate','installed_prelude_check','shared_code','phase_id','reused_job','input_aliases') if k in original})
                    side=False
            spec=recipe(name,req,files,sr,row.get('source_stage'))
            if side:spec['legacy_scope']=True
            return spec
    raise ToolFeedbackError('Task code not found in this stage library.')


def static_row(name):
    # Consult the immutable per-stage index only. This cannot select a live case.
    from .library_index import stamp, frozen
    for home in homes():
        if (item:=frozen(*stamp(home)).get(name)):return item
    return {}

def with_origins(q,receipt,proof):
    """Attach provenance to known historical slots without substituting a new artifact."""
    if not proof:return q
    expect(all(proof[k]==receipt[k] for k in ('job','request_sha256','result_sha256')),
           'Input origin must belong to the exact consumer Job.')
    entries=dict(q['inputs'])
    for key,fix in proof['slots'].items():
        base=entries.get(key)
        expect(base is not None and base['sha256']==fix['sha256'],'The consumer input digest differs.')
        expect(re.fullmatch('[0-9a-f]{24}',fix['origin_job']) and
               all(re.fullmatch(HEX,fix[k])for k in ('sha256','origin_request_sha256','origin_result_sha256')),
               'The input origin lacks a verified address.')
        name=fix['origin_artifact']
        expect(name and str(Path(name))==name and not Path(name).is_absolute() and '..'not in Path(name).parts,
               'Expected a producer-relative artifact path.')
        computed=te.digest((fix['origin_job']+chr(0)+name+chr(0)+fix['sha256']).encode())
        expect(key=='job_artifact_'+computed[:32] and all(k not in base or v==base[k]for k,v in fix.items()),
               'The exact Job artifact handle differs from its origin.')
        entries[key]=dict(base,**fix)
    return dict(q,inputs=entries)

def traced(name,rec,link):
    """Verify a command-backed note against the frozen owner and code receipt."""
    folder,value=rec
    evidence=value.get('source_job',{}).get('tool_evidence') or {}
    expect(link.get('kind')=='direct'and link['stage']==ROLE and
        link['tool']in ('run_case_command','run_case_skill','poll_case_command') and
        name=='workbench:'+value['id'] and link['provenance']==file_hash(folder/'PROVENANCE.json')
        and link['trace_sha256']==evidence.get('trace',{}).get('sha256')
        and (link['round_index'],link['tool_index'],link['tool'])==tuple(evidence.get(k)for k in ('round_index','tool_index','tool_name')),
        'Historical method identity or its owner command differs.')
    wl._promotion_files(folder,value)
    spec=load_code(link['id'])
    expect(spec['stage'] in (None,ROLE) and spec['request'].get('source_id')==link['source_id']
        and all(spec['receipt'].get(k)==link[k]for k in ('job','request_sha256','result_sha256')),
        'The retained command no longer identifies the same code or source.')
    return dict(spec,id=name)

def method_view(page):
    if (page.get('reuse_scope') or {}).get('quality')!='reference':
        return page
    return {k:v for k,v in page.items() if k not in
            ('reuse_entry','next_tool','current_invocation','invocation','invoke')}

def describe_source_entry(reply,name):
    meta=static_row(name)
    if ref:=meta.get('worked_example'):
        reply['worked_example']=ref
    if option:=meta.get('current_option'):reply['current_option']=option
    from .library_index import eligible
    if not eligible(meta):
        # A historical id may still be opened, read, edited and mounted.
        # Do not turn it into a current method on direct lookup.
        reply['reuse_scope']=dict(quality='reference',limit=meta.get('limit') or
            'Historical method. Use the retained code as an example. Its original binding is not a current invocation.')
    elif meta.get('quality')=='adapt':
        reply['reuse_scope']=dict(quality=meta['quality'],limit=meta.get('limit',''))
    return reply

def from_skill(name,record=None):
    # Keep specialized, explicitly qualified transfer templates on their native path.
    rec=record or exact(name)
    if not rec:return None
    folder,value=rec
    sr=value.get('source_job') or {}
    if not sr.get('job') or not sr.get('request_sha256') or not sr.get('result_sha256'):
        if sr.get('tool_evidence')and (link:=static_row(name).get('trace_code')):
            return traced(name,rec,link)
        return None
    if value.get('qualified') or value.get('qualification') or value.get('transfer_template') or (folder/'QUALIFIED.json').is_file():return None
    if not (folder/'SOURCE_REQUEST.json').is_file() and value.get('code'):return None
    raw={k:v for k,v in value.items()if k!='id'}
    fingerprint=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()[:16]
    expect(name=='workbench:'+value['id'] and value['id']==value['name']+'-'+fingerprint,'Published method identity changed.')
    _,scripts=wl._promotion_files(folder,value)
    qb=(folder/'SOURCE_REQUEST.json').read_bytes()
    rb=(folder/'SOURCE_RESULT.json').read_bytes()
    expect(te.digest(qb)==sr['request_sha256'] and te.digest(rb)==sr['result_sha256'],'Retained job hashes do not match.')
    q=json.loads(qb);r=json.loads(rb)
    expect(q['argv']==value['example_argv'] and q['code']==sr['code']==value['code']
           and r['status']=='completed','The owner method does not match its successful Job.')
    files={k:v.read_bytes() for k,v in scripts.items()}
    expect(all(te.digest(files[k])==q['code'][k]['sha256'] for k in files),'Script snapshot changed.')
    return recipe(name,q,files,sr,sr.get('stage'))

def load(name,root=None):
    return load_code(name,root) if name.startswith('task-code:') else from_skill(name)

def _shared_method(ref,script):
    """A selector can include a script; its parent method is the callable ID."""
    raw=str(ref)
    base,sep,tail=raw.partition('/')
    if sep and tail==script and base.startswith(('task-code:','workbench:')):
        return base
    return raw

def _entry_file(argv):
    # A later filename may be inert data. Only a direct Python entry counts.
    for i,token in enumerate(argv[1:],1):
        if token.startswith('/code/') and token.endswith('.py') and inline(argv[:i]+['-c','pass'])==i+1:
            return token[6:]

def _paired_mount(q,files):
    """A re-published file run may have mounted both aliases of one inline script."""
    shared=q.get('shared_code')or{}
    if len(files)!=2 or len(shared)!=2:return
    argv=q.get('argv')or[]
    entry=_entry_file(argv)
    if entry not in files:return
    other=next(k for k in files if k!=entry)
    if not other.endswith('.py') or files[entry]!=files[other]:return
    digest=te.digest(files[entry])
    if 'tested_'+digest[:20]+'.py' not in files:return
    if Path(other).stem.encode() in files[entry] or any(other in a for a in argv):return
    ids=set()
    for key in files:
        meta=shared.get(key)or{}
        if meta.get('adapted') or meta.get('sha256')!=digest or (q.get('code')or{}).get(key,{}).get('sha256')!=digest:return
        method=_shared_method(meta.get('method')or'',key)
        if not method.startswith(('task-code:','workbench:')) or '/' in method:return
        ids.add(method)
    if len(ids)==1:return entry,other

def recipe(name,q,files,receipt,stage):
    if any(key.startswith('job_artifact_') and not all(v.get(k) for k in ('origin_job','origin_artifact','origin_request_sha256','origin_result_sha256')) for key,v in q.get('inputs',{}).items()):
        q=with_origins(q,receipt,static_row(name).get('recovered_origins'))
    source,argv=python_files(q['argv'])
    expect(all(source[k]==files[k] for k in source.keys() & files.keys()),'Inline script name collides with a source file.')
    pair={}
    if source and len(files)==1:
        physical=next(iter(files));virtual=next(iter(source))
        if physical!=virtual and physical.endswith('.py') and files[physical]==source[virtual]:
            pair['inline_pair']=(physical,virtual)
    if not source and (aliases:=_paired_mount(q,files)):
        pair['inline_pair']=aliases
    files={**files,**source}
    expect(files,'This is a documented procedure without code.')
    for filename in files:
        expect(bool(filename) and not Path(filename).is_absolute() and '..' not in Path(filename).parts
               and str(Path(filename))==filename and '\x00' not in filename,'Use simple relative code filenames.')
    return dict(id=name,request=q,argv=argv,files=files,receipt=receipt,stage=stage,**pair)



def single_source(spec):
    # The original file/argv pair remains intact for historical signature checks.
    if not spec.get('inline_pair'):return spec
    physical,virtual=spec['inline_pair']
    if virtual not in spec['files']:return spec
    argv=list(spec['argv'])
    pos=inline(spec['request']['argv'])
    if pos is not None:argv[pos-1]='/code/'+physical
    return dict(spec,argv=argv,files={physical:spec['files'][physical]})

def _script_directory(path,*,nested=False):
    path.mkdir(mode=0o700,exist_ok=True)
    st=path.lstat()
    # Legacy nested script directories inherited umask below two private ancestors.
    private=not st.st_mode&0o022 if nested else stat.S_IMODE(st.st_mode)==0o700
    expect(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and private,
           'Private sandbox script cache required.')

def _cache_script(file,raw,h,filename,request,revision=None):
    import fcntl
    def identity(s):
        return s.st_dev,s.st_ino,s.st_uid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    # A digest-local lock spans the existence check and atomic rename. A dead
    # writer can leave a private temp file, never a partially linked script.
    guard=os.open(file.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(guard,fcntl.LOCK_EX)
        for attempt in range(2):
            cold=not os.path.lexists(file)
            if cold:
                fd,tmp=tempfile.mkstemp(dir=file.parent)
                try:
                    with os.fdopen(fd,'wb') as out:
                        out.write(raw)
                        os.fchmod(out.fileno(),0o400)
                    expect(not os.path.lexists(file),'Script cache changed during publication.')
                    os.rename(tmp,file)
                finally:
                    Path(tmp).unlink(missing_ok=True)
            st=file.lstat()
            expect(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and
                   stat.S_IMODE(st.st_mode)==0o400 and st.st_nlink==1,
                   'Private read-only script cache file required.')
            digest=file_hash(file)
            expect(identity(st)==identity(file.lstat()),'Script cache changed during verification.')
            if digest==h:return
            # A stable corrupt cache entry is never served. Preserve its inode
            # separately. Only the independent, verified Job can authorize repair.
            expect(not cold and not attempt,'Script materialization failed.')
            held=Path(tempfile.mkdtemp(dir=file.parent,prefix='.rejected-'))/'script'
            expect(identity(st)==identity(file.lstat()),'Script cache changed before isolation.')
            os.rename(file,held)
            expect(request is not None,'Invalid script cache entry isolated.')
            # A reviewed projection has its own sealed digest. The retained
            # request authenticates its source, not the mounted revision.
            if revision is not None:
                expect(revision==(filename,h),'Source script differs from the verified revision.')
                continue
            saved=(request.get('code') or {}).get(filename)
            expect(saved.get('sha256')==h if saved else python_files(request['argv'])[0].get(filename)==raw,
                   'Source script differs from the retained Job.')
    finally:
        os.close(guard)

def paths(files):
    return _script_paths(files,None)

def _script_paths(files,request,*,revision=None):
    # The sandbox independently verifies each script again when copying into /code.
    # Legacy v2 writers publish with os.replace and do not take the digest lock.
    root=Path(tempfile.gettempdir()).resolve()/('dex-methods-v3-'+str(os.getuid()))
    _script_directory(root)
    result={};hashes={}
    for filename,raw in files.items():
        h=te.digest(raw);folder=root/h
        _script_directory(folder)
        file=relative_path(folder,filename)
        expect(file==folder/filename,'Script cache path must not contain links.')
        parent=folder
        for part in Path(filename).parent.parts:
            parent=parent/part
            _script_directory(parent,nested=True)
        _cache_script(file,raw,h,filename,request,revision)
        result[filename]=file;hashes[filename]=h
    return result,hashes

def _source_revision(name):
    if not isinstance(name,str) or not name.startswith(('workbench:', 'task-code:')) or '/' in name:return None
    from .library_index import _bundle,stamp
    for home in homes():
        versions=_bundle(*stamp(home)).get('verified_revisions',{})
        job=versions.get('names',{}).get(name)
        if job:
            row=versions['jobs'][job]
            expect(name in row['names'],'Method and verified source revision differ.')
            return job,row
    return None

def _endpoint_row(spec):
    """D only. Match the exact owner, alias, successful receipt and sole entry."""
    exact=_source_revision(spec.get('id'))
    if not exact or spec.get('stage') not in (None,ROLE):return None
    job,row=exact
    receipt=spec['receipt']
    if receipt.get('job')!=job or any(receipt.get(k)!=row[k] for k in ('request_sha256','result_sha256')):return None
    key=row['script']
    if spec['argv'][1:2]!=['/code/'+key] or set(spec['files'])!={key} or spec.get('inline_pair'):return None
    if te.digest(spec['files'][key])!=row['before']:return None
    return row

def _endpoint_source(spec,row):
    # Apply checked literal edits to a detached view before rebinding user inputs.
    files=dict(spec['files'])
    edit_bound_source(spec['files'],files,row['edits'],lambda s:s,{})
    expect(te.digest(files[row['script']])==row['after'],'The checked Dynamics source revision differs.')
    return dict(spec,files=files)

def repeated_mount(name,prior,argv):
    # An old command can restate its existing bare code_files selection.
    # Only the exact prior method, entry and two original digests qualify.
    if isinstance(name,Bound) or not (exact:=_source_revision(name)):return name
    _,row=exact
    key=row['script']
    source=(prior.get('shared_code') or {}).get(key) or {}
    if (source.get('method')!=name or source.get('sha256')!=row['before']
            or (prior.get('code') or {}).get(key,{}).get('sha256')!=row['before']):return name
    def entry(args):
        pos=inline(args)
        if pos is not None:
            return 'inline' if te.digest(args[pos].encode())==row['before'] else None
        return 'file' if _entry_file(args)==key else None
    before=entry(prior['argv'])
    return name+'/'+key if before and before==entry(argv) else name

def _endpoint_card(spec,row):
    name=spec['id']
    return dict(sha256=row['after'],original_sha256=row['before'],original_path=name+'/'+row['script'],
        usage='Post-step pose. The original Job and its record stay archived. Set edits[].script to the full method ID for the current source. Omitted or file selectors and explicit argv use the archive.')

def _select_endpoint(spec,row,req,argv):
    edits=req.get('edits')
    if not edits:
        return _endpoint_source(spec,row) if argv is None and 'replay_evidence' not in req else spec
    if not isinstance(edits,(tuple,list)):return spec
    current=[isinstance(e,dict) and e.get('script')==spec['id'] for e in edits]
    if not any(current):return spec
    expect(all(current) and argv is None and 'replay_evidence' not in req,
           'Choose one source version. Full method ID edits use the current source without explicit argv.')
    req['edits']=[dict(e,script=row['script']) for e in edits]
    return _endpoint_source(spec,row)

def published(reference,require_script=False):
    name,sep,script=reference.partition('/')
    spec=load(name)
    if not spec:return None
    revision=None
    if not sep and (row:=_endpoint_row(spec)):
        spec=_endpoint_source(spec,row)
        revision=(row['script'],row['after'])
    files=spec['files']
    if sep:
        expect(script in files,'Select a declared script from the current method card.')
        files={script:files[script]}
    elif require_script:
        files=single_source(spec)['files']
        expect(len(files)==1,'Select one of the method scripts.')
    return _script_paths(files,spec['request'],revision=revision)



def compiled_aliases(q):
    parent=q.get('control_parent') or {}
    ref=parent.get('reference_handle','')
    if not re.fullmatch(r'(?:compiled|parent_compiled|preflight_[0-9a-f]{64}|probe_[0-9a-f]{20}_[0-9a-f]{64})_reference[.]npz',ref):return set()
    # In the native Workbench the selected reference uses the same compiled
    # model, initial state and object bindings as the current guide.
    stem='compiled_' if ref=='parent_compiled_reference.npz' else ref.removesuffix('reference.npz')
    if parent.get('model_handle')!=stem+'model.mjb':return set()
    names=q['inputs']
    aliases=set()
    for key,seal in [('reference.npz','reference_sha256'),('model.mjb','model_sha256'),
                     ('INITIALIZATION.npz','reset_sha256'),('BINDINGS.json',None)]:
        short='compiled_'+key
        digest=names.get(short,{}).get('sha256','')
        canonical=ref if key=='reference.npz' else stem+key
        if (re.fullmatch(HEX,digest) and digest==names.get(canonical,{}).get('sha256')
                and (not seal or digest==parent.get(seal))):
            aliases.add(short)
    return aliases


def parent_replay_aliases(q):
    # Exact role declaration AND matching original seals. Equal bytes alone cannot select a role.
    name='actual_execution.npz'
    declared=q.get('input_aliases') or {}
    if declared.get(name)!='parent_'+name:return {}
    inputs=q['inputs']
    out={}
    for alias in ('actual_execution.npz','actual_model.mjb','actual_EXECUTION.json','actual_protocol.json'):
        key='parent_'+alias
        if declared.get(alias)!=key:continue
        digest=inputs.get(alias,{}).get('sha256','')
        expect(bool(re.fullmatch(HEX,digest)) and digest==inputs.get(key,{}).get('sha256'),
               'The original replay alias does not have the same seal as its declared parent.')
        out[alias]=key
    return out

def components(spec):
    q=spec['request']
    sources='\n'.join(v.decode('utf8','replace')for k,v in spec['files'].items() if k.endswith('.py'))
    text='\n'.join([sources,*spec['argv']])
    groups={};slots={};direct=[]
    for h,meta in q['inputs'].items():
        if meta.get('contact_archive_member'):continue
        m=ADDRESSED.fullmatch(h)
        if m:
            kind=m[1].split('_',1)[0]
            groups.setdefault(kind,{}).setdefault(m[1],[]).append((h,m[6]))
        elif SOURCE_MOUNT.match(h) or meta.get('origin_job'):
            slots[h]=meta
        else:direct.append(h)
    return text,groups,slots,direct

def transfer(spec,request,argv=None):
    # A selection binds one complete set of current inputs. Keep every legacy
    # input on a normal replay. An adapted single script may not need ancillary
    # probes which were attached only for exploratory work on the old source.
    edited=any(key in request for key in ('parameters','object_pair','windows_s'))
    if argv is not None and edited:raise ValueError('Choose argv or the named parameter fields.')
    adapt_history=(
        ('replay_evidence' in request or any(k!=v for k,v in (request.get('objects') or {}).items()))
        and argv is None and not any(request.get(k) for k in ('edits','inputs','input_overrides','role_values','control_output'))
        and not spec['request'].get('control_parent') and any(n.startswith('history_')for n in spec['request']['inputs']))
    args,meta=program_api.arguments(spec,request,(edited or adapt_history) and not request.get('argv_updates') and not request.get('extra_argv'))
    tmp=dict(spec,argv=argv if argv is not None else args)
    text,groups,slots,direct=components(tmp)
    if edited and meta.get('fixed_args') and not spec['request'].get('control_output') and len(spec['files'])==1:
        groups={k:{pref:items for pref,items in table.items() if any(h in text for h,_ in items)} for k,table in groups.items()}
        groups={k:v for k,v in groups.items()if v}
        # Keep every ordinary input. Imported readers use fixed /inputs paths
        # for the current model, bindings, original GT and reference even if
        # those names never occur in a caller's script.
        if 'recorded_draft' in text or 'recorded_probe' in text:
            direct=list(dict.fromkeys([*direct,'compiled_model.mjb','compiled_BINDINGS.json',
                      'compiled_reference.npz','original_native_reference.npz']))
    return text,groups,slots,direct,tmp['argv'],meta

def single_guide(q,slots,text):
    """A sole sealed guide has one role. Never merge a separate baseline or multi-guide comparison."""
    if ROLE!='reference.kinematics' or q.get('kinematic_candidate'):return None
    if any(k.startswith('kinematic_') or k.endswith('reference.npz') for k in q['inputs']):return None
    if any(k in text for k in ('compiled_reference.npz','iterdir(','listdir','glob(')):return None
    names=artifact_slots(slots,text)
    if len(names)!=1:return None
    k=names[0];meta=slots[k]
    if (k.startswith('job_artifact_') and meta.get('origin_artifact')=='reference.npz'
            and re.fullmatch('[a-f0-9]{24}',meta.get('origin_job') or '')
            and all(re.fullmatch(HEX,meta.get(f) or '') for f in ('sha256','origin_request_sha256','origin_result_sha256'))):
        return k

def offer(spec,brief=False):
    endpoint=None if brief else _endpoint_row(spec)
    if endpoint:spec=_endpoint_source(spec,endpoint)
    spec=single_source(spec)
    q=spec['request'];name=spec['id'];text,groups,slots,direct=components(spec)
    meta=program_api.inspect(spec)
    request={};opts=dict(name=name,reason='Apply the retained method to the current inputs',wait_s=30)
    role=spec['stage'] or ROLE
    if role=='reference.scene_completion' and (q.get('scene_handle') or 'model.mjb' in direct or any(s.startswith('candidate_')for s in slots)):
        opts.update(scene_handle='<current scene_handle>')
    elif role=='reference.kinematics' and (q.get('kinematic_candidate') or 'compiled_reference.npz'in direct):
        request.update(candidate_id='<current candidate_id or parent>')
    if q.get('control_output') and not groups.get('preflight'):
        opts['control_reference']='<chosen control_reference>'
    if groups.get('preflight'):
        if len(groups['preflight'])==1:opts['control_reference']='<chosen preflight_id>'
        else:request['preflights']=['<choose preflight_id>']*len(groups['preflight'])
    if groups.get('probe'):
        probes=[dict(preflight_id='<selected probe parent>',probe_id='<selected probe>')for p in groups['probe']]
        if len(probes)==1:opts['probe']=probes[0]
        else:request['probes']=probes
    if groups.get('draft'):request['drafts']=['<selected draft_id>']*len(groups['draft'])
    ids=set(OBJECT.findall(text))
    if role=='reference.native_operation':
        fragments,complete,_=program_api.assembled_roles(spec['files'])
        ids=(ids-fragments)|complete
    ids=sorted(ids)
    if ids:request['objects']={x:'<matching current object>'for x in ids}
    if slots:
        specific=artifact_slots(slots,text)
        if single_guide(q,slots,text):
            request['candidate_id']='<selected candidate_id or parent>'
        elif specific:
            request['inputs']={str(i):input_prompt(slots[h],h,role)for i,h in enumerate(specific)}
    if request:opts['request']=request
    ret=dict(tool='run_case_skill',arguments=opts,outputs=q.get('declared_outputs',[]),source_job=spec['receipt']['job'])
    if slots:
        ret['slots']=[slots[k].get('origin_artifact')or k for k in specific]
        if len(specific)>1:
            # Preserve the public slot numbers even when a historical map was
            # sorted during serialization. Resolve positional arguments from argv.
            layout={}
            for n,h in enumerate(specific):
                places=[i for i,arg in enumerate(spec['argv']) if h in arg]
                if places:layout[str(n)]=places
            if layout:ret['slot_to_argv']=layout
        if any(k.startswith('job_artifact_') for k in specific):
            ret['input_example']='request.inputs=previous_job_or_result' if len(specific)==1 or same_producer(specific,slots) else 'request.inputs=[first,second,...] in slot order'
    ret['binding']=binding_notes(spec,text)
    if sites:=program_api.scene_choices(spec):
        hints=ret['binding']
        for key in sorted({k for d in sites.values()for k in d}):
            if key not in hints['check_on_change']:hints['check_on_change'].append(key)
        if not brief:
            hints['source_lines']=sites
            hints['edit_example']={'request.edits':[dict(script=next(iter(sites)),old='<unique source fragment>',new='<current choice>')]}
    if role=='reference.native_operation' and parent_replay_aliases(q):
        ret['binding']['observed_replay']='Selected parent replay. The control output parent is a separate choice.'
    if single_guide(q,slots,text):
        ret['binding']['guide']='candidate_id supplies the only guide from this owner. Alternatively pass request.inputs={"0":{"job":source_job}}.'
    if 'options' in meta:
        _,params=meta['options']
        if spec['receipt'].get('adapt_defaults') is not None:
            ret['binding']['parameters']=spec['receipt']['parameter_types']
            ret['binding']['parameter_defaults']=params
        else:
            ret['binding']['parameters']={k:('list' if isinstance(v,list) else type(v).__name__)for k,v in params.items()}
        ret['binding']['adapt']='request.parameters accepts replacements by key. Values already supplied here need no separate object mapping.'
    if 'object_pair' in meta:
        ret['binding']['object_pair']={'request.object_pair':meta['object_pair'][0],'select':'Two current GT object IDs, in role order. Set both roles together to change the ordered pair.'}
    if 'windows_s' in meta:
        ret['binding']['time_windows']='request.windows_s=[[start_s,end_s], ...] on the current clock'
        if meta.get('fixed_args') and not q.get('control_output'):
            new=transfer(spec,{'windows_s':[[0,1]]})[1]
            ret['binding']['when_retimed']=sorted(new)
            reduced={k:v for k,v in request.items() if k not in ('probes','drafts','preflights') or k[:-1]in new}
            reduced.update(windows_s=[['<start_s>','<end_s>']])
            if 'object_pair'in meta:reduced.update(object_pair=meta['object_pair'][0])
            ret['binding']['retimed_request']=reduced
            if 'probe'not in new and 'probe'in opts:
                ret['binding']['omit_when_retimed']=['probe']
    if meta.get('check_geometry') and 'indexed bodies or geometry' not in ret['binding']['check_on_change']:
        ret['binding']['check_on_change'].append('indexed bodies or geometry')
    if meta.get('check_channels') and 'indexed joint or control channels' not in ret['binding']['check_on_change']:
        ret['binding']['check_on_change'].append('indexed joint or control channels')
    if meta.get('sample_slots'):
        ret['binding']['request.sample_times_s']=[v[-1] for v in meta['sample_slots']]
        ret['binding']['sample_scope']='Nearest lookups only, in code order. Choose current seconds with surrounding samples. Other events are unchanged.'
    if (meta.get('sample_slots') or meta.get('time_constant')or meta.get('windows_s')) and 'fixed source timing' not in ret['binding']['check_on_change']:
        ret['binding']['check_on_change'].append('fixed source timing')
    if spec.get('legacy_scope'):ret['binding']['historical_scope']='code snapshot only. Control eligibility unknown. Use as an editable program.'
    if spec['receipt'].get('adapt_defaults') is not None:
        prepared=spec['receipt']
        if prepared.get('authority')=='engineering_qualification':
            ret['binding']['check_on_change']=prepared.get('recheck_inputs',['current motion and hand geometry'])
            if prepared.get('parameter_selection'):
                opts.setdefault('request',{})['parameters']=prepared['parameter_selection']
    if role=='reference.native_operation' and slots and any(h.startswith('history_') for h in specific):
        from .library_history import describe as describe_history
        describe_history(spec,slots,specific,ret)
    if role=='reference.native_operation' and slots and any(k.startswith('job_artifact_')for k in specific):
        from .library_projection import describe as describe_projection
        describe_projection(spec,slots,specific,ret)
    if brief:return ret
    if endpoint:
        ret['source_version']=_endpoint_card(spec,endpoint)
        ret['binding']['edit_example']={'request.edits':[dict(script=name,old='<unique source fragment>',new='<current choice>')]}
    return dict(ret,code_files=[name],read_code=[name] if endpoint else [name+'/'+p for p in spec['files']],
        editable_argv=editable(spec),source_stage=spec['stage'],auto_inputs=direct,
        selected_inputs={k:list(v)for k,v in groups.items()},original_slots=artifact_slots(slots,text),
        usage='Same-case mounts resolve directly. Else choose new semantic inputs. request.argv_updates uses zero-based editable_argv positions. Edit a unique span of the shown source with request.edits. Current inputs are rebound for you. Recheck physical parameters, contact and GT on the new case. Never import historical controls as evidence.')


def editable(spec):
    if spec['receipt'].get('adapt_defaults') is not None:
        return program_api.arguments(spec,{},False)[0]
    return spec['argv']

class Bound(str):
    """Only constructed in the host, serialized as its immutable method id."""
    def __new__(cls,name,files,original):
        obj=str.__new__(cls,name);obj.files=files
        obj.original={k:te.digest(raw) for k,raw in original.items()}
        return obj

def provenance(name,script,digest):
    # The origin is an address for editable code, not proof of the bytes executed.
    value=dict(method=_shared_method(name,script),sha256=digest)
    if '/'in str(name):value['selected_file']=True
    if isinstance(name,Bound) and getattr(name,'inline_entry',None)==script:
        value['inline_entry']=True
    if isinstance(name,Bound) and (witness:=getattr(name,'bound_check',None)) and witness[0]==script:
        value['bound_check']=witness[1]
    if isinstance(name,Bound) and name.original[script]!=digest:
        value.update(adapted=True,source_sha256=name.original[script])
    if not isinstance(name,Bound) and (exact:=_source_revision(name)):
        _,row=exact
        if row['script']==script and row['after']==digest:
            value.update(adapted=True,source_sha256=row['before'])
    return value

def identities(q):
    """Separate a mounted file from the program actually submitted to Python."""
    shared=q.get('shared_code')or{}
    if not shared:return {}
    argv=q.get('argv') or []
    slot=inline(argv)
    direct=None
    if slot is not None:
        raw=te.digest(argv[slot].encode())
        origins=[k for k,v in shared.items() if v.get('sha256')==raw and
                 (k=='tested_'+v.get('source_sha256',raw)[:20]+'.py' or v.get('inline_entry') is True)]
        if len(origins)==1:direct=origins[0]
    else:
        direct=_entry_file(argv)
    code=q.get('code')or{}
    valid={k:dict(v,method=_shared_method(v['method'],k)) for k,v in shared.items() if v.get('method') and
           re.fullmatch(HEX,v.get('sha256')or'') and code.get(k,{}).get('sha256')==v['sha256']}
    if 'execution_code' in q:
        valid={k:v for k,v in valid.items() if k in q['execution_code']}
    mounted={v['method'] for v in valid.values()}
    used=set()
    result={}
    if direct in valid:
        used.add(valid[direct]['method'])
        result['source_methods']=sorted(used)
        if valid[direct].get('adapted'):
            result['adapted_script']=True
    unproven=mounted-used
    if unproven:result['retained_method_sources']=sorted(unproven)
    return result

def attach_identity(result,bench,request,folder):
    """Project only identities justified by the retained execution, also after poll/resume."""
    result.update(identities(request))
    if result.get('status')=='failed' and 'chosen anchor gap' in result.get('output_tail',''):
        # Optional feedback must not hide the original command's failure.
        try:_anchor_witness(result,bench,request,folder)
        except (ToolFeedbackError,KeyError,AttributeError,IndexError,OSError,RuntimeError,ValueError,TypeError,OverflowError,EOFError):pass
    argv=request.get('argv')or []
    if len(argv)!=4 or argv[0]!='python' or not argv[1].startswith('/code/') or argv[2]!='/code/request.json':return
    driver=Path(argv[1]).name
    if set(request['code'])!={driver,'request.json'}:return
    # Older installed workbench scripts used the same archived request format.
    # Comparison includes the complete invocation and both script/config digests.
    for row in bench.installed_methods():
        cmd=row.get('run_argv')or ()
        if len(cmd)!=len(argv)or argv!=[cmd[0],'/code/'+Path(cmd[1]).name,*cmd[2:]]:continue
        digest=row['scripts'][driver]['sha256']
        if request['code'][driver]['sha256']!=digest:continue
        if any(file_hash(relative_path(folder/'code',k))!=v['sha256']for k,v in request['code'].items()):continue
        result.update(installed_method='installed:'+row['name'],installed_script_sha256=digest)
        return

def edit_script(name,method):
    if not isinstance(name,str):return name
    if method and name.startswith(method+'/'):name=name[len(method)+1:]
    elif name.startswith('/code/'):name=name[6:]
    expect(':' not in name and all(x not in ('','.','..') for x in name.split('/')),
           'Select a source file of this method, using its name or exact read_code reference.')
    return name

def edit_bound_source(original,files,edits,sub,updates,*,method=None):
    """Match what was shown to the author, preserving the chosen current mounts.

    Editing an existing current literal also works. A collision, a partial handle,
    or a conflicting numeric override cannot select an occurrence by accident.
    """
    expect(isinstance(edits,(list,tuple)),'Use a list of exact source edits.')
    source=dict(original)
    obsolete={old for old,new in updates.items()if old!=new and old not in updates.values()}
    for edit in edits:
        expect(isinstance(edit,dict) and all(isinstance(edit.get(k),str) for k in ('old','new')),
               'Give old and new Python fragments as strings.')
        a,b=edit['old'].encode(),edit['new'].encode()
        expect(a,'Use a nonempty exact source fragment.')
        if 'script' in edit:
            name=edit_script(edit['script'],method)
        else:
            # A method may include helper modules and a -c entry point. Only
            # infer a file when both views agree on one unambiguous target.
            targets=[k for k,v in files.items() if k.endswith('.py') and (a in source[k] or a in v)]
            expect(len(targets)==1,'Select one script from read_code for the edit. The fragment must occur exactly once.')
            name=targets[0]
        expect(isinstance(name,str) and name in files and name.endswith('.py'),'Select one retained Python source.')
        raw=source[name];actual=files[name]
        error='Choose one exact occurrence in '+name
        expect(a and raw.count(a)<=1,error)
        if a in raw:
            anchor=sub(edit['old']).encode()
            expect(anchor and actual.count(anchor)==1 and (anchor==a or a not in actual),error)
            # Check whole-fragment substitution as well. A partial mount name
            # must not accidentally edit a shared prefix in the current path.
            left,right=raw.split(a,1)
            expect(sub(raw.decode()).encode()==sub(left.decode()).encode()+anchor+sub(right.decode()).encode(),error)
            source[name]=left+b+right
            target=sub(edit['new']).encode() if anchor!=a else b
        else:
            anchor=a;target=b
            expect(actual.count(a)==1,error)
        result=actual.replace(anchor,target,1)
        expect(not any(re.search(rb'(?<![0-9A-Za-z_.-])'+re.escape(old.encode())+rb'(?![0-9A-Za-z_.-])', result) for old in obsolete),
               'The patch refers to a previous mount. Edit the displayed original or the current binding consistently.')
        files[name]=result

def resolved(bench,key):
    resolve=getattr(bench,'resolve_input',None)
    return resolve(key) if resolve else None

def bind(spec,bench,role,*,request=None,argv=None,input_handles=(),phase_id=None,scene_handle=None,
         probe=None,control_reference=None,extra_argv=(),input_overrides=None,role_values=None,**kw):
    stage=spec.get('stage')
    expect(not stage or stage==role,'This method belongs to another stage. Read its source for adaptation.')
    q=spec['request'];req=dict(request or {})
    endpoint=_endpoint_row(spec) if role==ROLE else None
    original=spec['files']
    if endpoint:spec=_select_endpoint(spec,endpoint,req,argv)
    named=None
    if argv is None and spec.get('inline_pair'):
        named,virtual=spec['inline_pair']
        spec=single_source(spec)
        if isinstance(req.get('edits'),(tuple,list)):
            req['edits']=[dict(e,script=named) if isinstance(e,dict) and edit_script(e.get('script'),spec['id'])==virtual else e
                          for e in req['edits']]
    allowed={'objects','object_pair','edits','parameters','windows_s','sample_times_s','argv_updates','inputs','candidate_id','probe','probes','preflights','drafts',
             'input_overrides','extra_argv','role_values','control_reference','scene_handle','control_output','replay_evidence'}
    expect(not set(req)-allowed,'Use the named request slots in the card: '+', '.join(sorted(allowed)))
    for key,arg in [('probe',probe),('control_reference',control_reference),('scene_handle',scene_handle),
                    ('input_overrides',input_overrides),('role_values',role_values),('extra_argv',extra_argv)]:
        if arg:
            expect(key not in req or req[key]==arg,'Conflicting '+key)
            req[key]=arg
    text,groups,slots,direct,selected_args,contract=transfer(spec,req,argv)
    handles=[s.removeprefix('/inputs/')for s in input_handles or ()]
    updates={};required=[]
    chosen=req.get('control_reference')
    old_parent=(q.get('control_parent') or {}).get('reference_handle')
    if chosen:
        chosen=chosen.removeprefix('/inputs/')
        if re.fullmatch(HEX,chosen):chosen='preflight_'+chosen+'_reference.npz'
        expect(bool(re.fullmatch(r'(?:compiled|parent_compiled|preflight_[0-9a-f]{64}|probe_[0-9a-f]{20}_[0-9a-f]{64})_reference\.npz',chosen)),
               'Use your chosen control reference or exact preflight_id.')
    if req.get('probe'):
        expect(not req.get('probes'),'Choose probe or probes, not both.')
        req['probes']=[req['probe']]
    for kind in ['probe','draft','preflight']:
        records=groups.get(kind,{})
        choices=req.get(kind+'s',[])
        expect(isinstance(choices,list) and (not choices or len(choices)==len(records)),
               'Choose the '+str(len(records))+' '+kind+' parent(s) in displayed order.')
        for i,(prefix,items) in enumerate(records.items()):
            sel=choices[i] if choices else None
            if kind=='preflight' and chosen and (len(records)==1 or old_parent==prefix+'_reference.npz'):
                expect(not sel or chosen=='preflight_'+sel+'_reference.npz','Selected control parents disagree.')
                sel=chosen.removesuffix('_reference.npz')
            if not sel:
                candidates=list(dict.fromkeys(m[1] for s in handles if (m:=ADDRESSED.fullmatch(s)) and m[1].startswith(kind+'_')))
                if len(candidates)==len(records):
                    sel=candidates[i] if kind!='probe' else None
            for h,suffix in items:
                new=h
                if sel and kind=='probe':
                    expect(isinstance(sel,dict) and all(re.fullmatch(HEX,str(sel.get(k,''))) for k in ['preflight_id','probe_id']),
                           'Use a real probe and its preflight_id.')
                    new=wl.resolve_skill_probe(bench,sel,suffix)
                elif sel:
                    expect(isinstance(sel,str),'Choose a '+kind+'_id.')
                    stem=kind+'_'+sel if re.fullmatch(HEX,sel) else sel
                    expect(re.fullmatch(kind+'_'+HEX,stem) or kind=='preflight' and stem in ('compiled','parent_compiled'),
                           'Use the '+kind+' ID from the current receipt.')
                    if stem=='parent_compiled' and suffix!='reference.npz':stem='compiled'
                    new=stem+'_'+suffix
                if not sel and not resolved(bench,new):
                    if h not in text and h!=old_parent and not any(x in text for x in ['listdir','glob(','iterdir(']):continue
                    required.append(kind+' #'+str(i+1));continue
                updates[h]=new
    scene=req.get('scene_handle');candidate=req.get('candidate_id')
    if role=='reference.scene_completion':
        expect(not candidate and not chosen and not req.get('probes'),'Choose this role’s scene_handle.')
        if not scene and (q.get('scene_handle') or 'model.mjb'in direct or any(s.startswith('candidate_')for s in slots)):
            required.append('current scene_handle')
    elif role=='reference.kinematics':
        expect(not scene and not chosen and not req.get('probes'),'Select the kinematic candidate_id.')
        if not candidate and (q.get('kinematic_candidate') or 'compiled_reference.npz' in direct):
            if q.get('kinematic_candidate') not in (None,'parent'):required.append('current candidate_id or parent')
            else:candidate='parent'
    else:expect(not scene and not candidate,'Use control_reference for dynamics.')
    overrides=dict(req.get('input_overrides') or {})
    needed=artifact_slots(slots,text)
    if len(needed)>1 and same_producer(needed,slots):
        picked=req.get('inputs')
        if (isinstance(picked,str) and re.fullmatch('[0-9a-f]{24}',picked) or
               isinstance(picked,dict) and picked.get('job') and not set(picked)&{'path','artifact','origin_artifact','handle'}):
            req['inputs']=[dict(picked if isinstance(picked,dict) else {'job':picked},
                artifact=slots[h]['origin_artifact'])for h in needed]
        elif isinstance(picked,list) and len(picked)==len(needed):
            names={k:slots[k]['origin_artifact']for k in needed}
            named={v['path'].removeprefix('/result/'):v for v in picked
                 if isinstance(v,dict) and v.get('job') and isinstance(v.get('path'),str)}
            if set(named)==set(names.values()) and len({str(v['job'])for v in named.values()})==1:
                req['inputs']=[named[names[h]]for h in needed]
    incoming=req.get('inputs')
    if role=='reference.native_operation' and isinstance(incoming,dict) and set(incoming) in ({'draft_id'},{'replay'}):
        auxiliary=[str(i)for i,h in enumerate(needed)if h.startswith('job_artifact_')]
        if len(auxiliary)==1:incoming={auxiliary[0]:incoming}
    normalized=normalize_inputs(incoming,needed)
    for key,s in normalized.items():
        ident=needed[int(key)] if str(key).isdigit() and int(key)<len(needed) else key
        expect(ident in slots and ident not in overrides,'Use a displayed artifact slot exactly once.')
        overrides[ident]=s
    expect(set(overrides)<=set(slots),'Replace only owner-selected auxiliary artifacts. Choose the whole scene/parent/probe to rebind physics.')
    projection=None
    if role=='reference.native_operation' and any(k.startswith('job_artifact_')for k in overrides):
        from .library_projection import choose as projected_input
        projection=projected_input(spec,slots,overrides,req,chosen,argv)
        if projection:
            direct.extend(projection['handles'])
            text+='\n'+'\n'.join(projection['row']['role_order'])

    scope=None
    if role=='reference.native_operation' and any(h.startswith('history_')for h in needed):
        from .library_history import adapt as bind_history
        attached=[n for n in handles if n.startswith('history_')]
        scope=bind_history(bench,spec,req,needed,slots,overrides,direct,
            argv is None and not any(req.get(k) for k in ('edits','extra_argv','argv_updates','role_values')))
        if scope is not None:
            expect(all(n in overrides.values() for n in attached),
                   'A supplied history mount differs from the selected trial. Use request.inputs to identify it.')
    else:
        expect('replay_evidence' not in req,'This method has no matching trial history inputs.')
    guide=single_guide(q,slots,text) if role=='reference.kinematics' else None
    for h in slots:
        if h not in needed and h not in overrides and not (h.startswith(('candidate_','kinematic_'))and h in text):continue
        if projection and h==projection['row']['slot']:
            updates[h]=projection['archive']
            continue
        new=slot_value(bench,overrides[h],slots[h]).removeprefix('/inputs/') if h in overrides else h
        if h==guide and h not in overrides:
            # Replace only the literal in this one program. The original runner mounts
            # the selected model, guide and reset together and rechecks their hashes.
            expect(isinstance(candidate,str) and (candidate=='parent' or re.fullmatch(HEX,candidate)),
                   'Select a candidate_id, parent or an explicit current Job.')
            new='compiled_reference.npz'
        elif h not in overrides and h.startswith('job_artifact_'):
            new=known_slot(bench,h,slots[h])
        if scene and h.startswith('candidate_'):
            alias=next((k for k in bench.scene_inputs(scene) if h.endswith('_'+k)),None)
            if alias:new=alias
            elif h not in overrides:required.append('current candidate file '+h.split('_')[-1])
        if candidate and h.startswith('kinematic_'):
            alias=next((k for k in bench.kinematic_inputs(candidate) if h.endswith('_'+k.removeprefix('compiled_'))),None)
            if alias:new=alias
        expect(re.fullmatch('[0-9A-Za-z_.-]+',new) and new not in ('.','..'),'Choose a current mount name.')
        updates[h]=new
    if required:
        raise ToolFeedbackError('Select '+', '.join(dict.fromkeys(required))+' in the method card. The original case files cannot be silently reused.')
    # An older release could seal declared edit waypoints before control_output existed.
    # The implicit compiled reference in that source is its sole command input. On an
    # explicit transfer bind this literal to the selected reference. Keep any explicit
    # additional mount, evidence and nontrivial references on their normal strict path.
    if (role=='reference.native_operation' and chosen and req.get('control_output')
            and not old_parent and not q.get('control_output') and argv is None
            and not groups.get('preflight') and not groups.get('probe')):
        source='compiled_reference.npz'
        explicit='/inputs/'+source
        exact=sum(text.count(c+explicit+c) for c in (chr(34),chr(39)))+selected_args.count(explicit)
        if (chosen!=source and source in direct and source not in handles and
                text.count(source)==exact>0):
            direct=[k for k in direct if k!=source]
            updates[source]=chosen
        # Some early control programs used a model-only replay alias with a parent
        # reference. Rebind exactly this pair, never an actual replay or observation.
        pair=('parent_compiled_reference.npz','actual_model.mjb')
        if set(q['inputs'])=={*pair,'task_card.json'} and all(
                text.count(h)==sum(text.count(c+'/inputs/'+h+c)for c in (chr(34),chr(39)))+selected_args.count('/inputs/'+h)>0
                for h in pair):
            model=('compiled_model.mjb' if chosen in ('compiled_reference.npz',pair[0])
                   else chosen.removesuffix('reference.npz')+'model.mjb')
            for h,current in zip(pair,(chosen,model)):
                if h==current:continue
                expect(h not in handles,'The selected control already binds its model and reference. Omit the other explicit '+h+'.')
                direct=[k for k in direct if k!=h]
                updates[h]=current
    replacements=dict(updates)
    files=spec['files']
    if role=='reference.native_operation' and req.get('objects'):
        fragments,complete,expanded=program_api.assembled_roles(files)
        if fragments:
            requested=req['objects']
            expect(not fragments.intersection(requested) and not any(
                isinstance(v,str) and program_api.ROLE_FRAGMENT.fullmatch(v)for v in requested.values()),
                'A script builds object IDs from suffixes. Use the complete IDs in the current method card.')
            if complete.intersection(requested):
                files=expanded
                text='\n'.join([text, *sorted(complete)])
    for key,val in (req.get('objects') or {}).items():
        expect(key in text and OBJECT.fullmatch(key) and OBJECT.fullmatch(val),'Use a displayed source object and its current object ID.')
        replacements[key]=val
    if replacements:
        rex=re.compile('|'.join((r'(?<![0-9a-zA-Z])'+re.escape(k)+r'(?![0-9a-zA-Z@])') if OBJECT.fullmatch(k) else re.escape(k) for k in sorted(replacements,key=len,reverse=True)))
        def sub(s):return rex.sub(lambda m:replacements[m[0]],s)
    else:sub=lambda s:s
    files={key:(sub(value.decode()).encode() if key.endswith('.py') else value) for key,value in files.items()}
    if 'object_pair' in req:program_api.adjust_pair(files,contract,req['object_pair'])
    if 'windows_s'in req:program_api.adjust_windows(files,contract,req['windows_s'])
    if 'sample_times_s'in req:program_api.adjust_samples(files,contract,req['sample_times_s'])
    if req.get('edits'):
        try:edit_bound_source(spec['files'],files,req['edits'],sub,updates,method=spec['id'])
        except ToolFeedbackError as error:
            if not endpoint or spec['files'] is not original:raise
            name=spec['id']
            raise ToolFeedbackError(f"{error} Archived {name}/{endpoint['script']}. For the current source, read {name} and set edits[].script={name}.") from error
    args=[sub(a)for a in selected_args]
    if projection:
        from .library_projection import install as install_projection
        install_projection(projection,files,args)
    if req.get('role_values'):
        args=wl.bind_project_invocation(args,req['role_values'])
    for key,value in (req.get('argv_updates') or {}).items():
        expect(str(key).isdigit() and 0<int(key)<len(args) and not args[int(key)].startswith(('/code/','/inputs/','/result/')),
               'Use the displayed index for a semantic parameter. Mounted inputs are bound separately.')
        args[int(key)]=value if isinstance(value,str)else json.dumps(value,ensure_ascii=False,separators=(',',':'))
    args.extend(req.get('extra_argv') or [])
    at=inline(q['argv'])
    if at is not None and argv is None and len(args)>=at and args[at-1]==spec['argv'][at-1]:
        # Preserve -c import and __file__ semantics, retaining its editable source as well.
        key=args[at-1].removeprefix('/code/')
        args[at-1:at]=['-c',files[key].decode()]
    expect(all(isinstance(x,str)for x in args) and len(args)>0,'Use a list of string arguments.')
    # All paths go back through the original per-role launcher, including the normal
    # parent checks, role sandbox, output seals, limits and executable policy.
    handles=list(dict.fromkeys([*handles,*direct,*updates.values(),*(x.removeprefix('/inputs/') for x in args if x.startswith('/inputs/'))]))
    opts=dict(argv=args,code_files=[Bound(spec['id'],files,original if endpoint else spec['files'])],declared_outputs=q.get('declared_outputs',[]),
              input_handles=handles,phase_id=phase_id,timeout_s=q.get('timeout_s')or 300,**kw)
    if endpoint and req.get('edits'):
        code=opts['code_files'][0]
        key=endpoint['script']
        code.edit_base=dict(path=spec['id']+('/'+key if spec['files'] is original else ''),
                            sha256=te.digest(spec['files'][key]),submitted_sha256=te.digest(files[key]))
    if named and inline(args) is not None and args[inline(args)].encode()==files[named]:
        opts['code_files'][0].inline_entry=named
    if role=='reference.native_operation':
        opts['code_files'][0].parent_replay=parent_replay_aliases(q)
        if chosen:
            opts['code_files'][0].compiled_aliases=compiled_aliases(q)-{x.removeprefix('/inputs/') for x in input_handles or ()}
    if scope is not None:
        catalog,seals,receipt=scope
        method=opts['code_files'][0]
        method.history_owner=bench
        method.history_snapshot=catalog
        method.history_receipt=receipt
        proof=dict(opts.get('expected_input_digests') or {})
        for h in set(handles).intersection(seals):
            expect(proof.setdefault(h,seals[h])==seals[h],'The requested input differs from this measured trial.')
        opts['expected_input_digests']=proof
    if (argv is None and not any(req.get(k) for k in ('edits','argv_updates','extra_argv','parameters'))):
        input_check(spec,opts,updates)
    proposal=q.get('control_output')
    if req.get('control_output')is not None:
        output=req['control_output'].removeprefix('/result/')
        expect(role=='reference.native_operation' and bool(chosen) and output.endswith('.json') and
               output in {x.removeprefix('/result/')for x in q.get('declared_outputs',[])}
               and (not proposal or proposal.removeprefix('/result/')==output),
               'Select the declared control file with its exact parent. Keep an existing control output unchanged.')
        proposal=output
    if role=='reference.native_operation' and (proposal or chosen):
        current=updates.get(old_parent,old_parent)
        if chosen and old_parent and current and chosen!=current:
            expect(old_parent=='compiled_reference.npz' and 'compiled_reference.npz' not in text,
                   'The method still uses a different physical parent. Adapt its control inputs.')
        opts.update(control_reference=chosen or current,control_output=proposal)
    elif role=='reference.kinematics':opts.update(candidate_id=candidate)
    elif scene:
        raise ToolFeedbackError('Bind a scene method only in the Prelude Library.')
    return opts

def invoke(spec,bench,**kw):
    try:
        plan=bind(spec,bench,ROLE,**kw)
        run=bench.run_kinematic if ROLE=='reference.kinematics' else bench.run
        result=run(**plan)
        if base:=getattr(plan['code_files'][0],'edit_base',None):result['edited_source']=base
        if receipt:=getattr(plan['code_files'][0],'history_receipt',None):
            result['replay_evidence']=receipt
        return result
    except (TypeError,OSError,ValueError,KeyError,IndexError) as e:
        raise ToolFeedbackError(f"{spec['id']}: {e}") from e

def describe(reply,record):
    if record[1].get('transfer'):reply.setdefault('transfer',record[1]['transfer'])
    if record[1].get('dependencies'):reply.setdefault('dependencies',record[1]['dependencies'])
    try:
        if any((record[1].get('source_job')or{}).get(k) for k in ('tool_evidence','job')):
            describe_source_entry(reply,reply['name'])
        spec=from_skill(reply['name'],record)
        if not spec:return reply
        spec=single_source(spec)
        entry=offer(spec)
        if row:=_endpoint_row(spec):spec=_endpoint_source(spec,row)
        reply.pop('invoke',None)
        reply.update(next_tool='run_case_skill',example_argv=editable(spec),
            code={k:dict(sha256=te.digest(v))for k,v in spec['files'].items()},
            code_mounts=dict(code_files=[spec['id']],read=dict(zip(spec['files'],entry['read_code']))),
            reuse_entry=entry)
    except (ValueError,OSError,KeyError,TypeError) as e:
        reply['unavailable']=str(e)
    return reply

def describe_code(reply,root):
    try:
        spec=load_code(reply['record']['id'],root)
        describe_source_entry(reply,reply['record']['id'])
        from .library_index import code_owner
        if owner:=code_owner(spec,root):reply['owner_method']=owner
        reply['reuse_entry']=offer(spec)
    except (ValueError,OSError,KeyError,TypeError) as e:reply['unavailable']=str(e)
    return reply


def card_for(method,inputs):
    # Distinguish case-tested code and a qualified transferable control method.
    x=method['reuse_entry'];missing=[key for key in x['auto_inputs'] if key not in inputs]
    status='engineering_qualified_template' if (method.get('source_job') or {}).get('authority')=='engineering_qualification' else 'owner_tested_template'
    return dict(status=status,kind='adapt',name=method['name'],tool=x['tool'],
                arguments_to_complete=x['arguments'],ready=False,ready_to_run=False,code_mounts=method['code_mounts'],
                required_input_handles=x['auto_inputs'],missing_current_handles=missing,
                usage='Choose current physical roles. Use method.reuse_entry to edit the script. Historical results do not attest to this scene.')


def artifact_slots(slots,text):
    broad=any(x in text for x in ['listdir','glob(','iterdir('])
    return [k for k in slots if (k in text or broad) and not k.startswith(('kinematic_','candidate_'))]

def input_prompt(origin,key,role):
    artifact=origin.get('origin_artifact')
    if role=='reference.kinematics' and artifact=='reference.npz':
        return '<current job or {"candidate_id": selected ID}>'
    if artifact:return '<current job producing '+artifact+'>'
    if key.startswith('image_'):return '<current image handle>'
    if key.startswith('history_'):return '<current history handle>'
    return '<selected current artifact>'

def same_producer(keys,slots):
    ids={tuple(slots[h].get(k)for k in ('origin_job','origin_request_sha256','origin_result_sha256'))for h in keys}
    if len(ids)!=1 or not all(next(iter(ids))):return False
    outputs={slots[h].get('origin_artifact') for h in keys}
    return len(outputs)==len(keys) and all(outputs)

def normalize_inputs(value,needed):
    """The existing single slot, a list in displayed order, or named slots."""
    if value is None:return {}
    if isinstance(value,(list,tuple)):
        expect(len(value)==len(needed),'Use one input per displayed slot in order, or name only the slots you are replacing.')
        return {str(n):v for n,v in enumerate(value)}
    if isinstance(value,str) or isinstance(value,dict) and any(k in value for k in
            ('job','handle','candidate_id','origin_job','evidence_handle','image_handle','input_handle')):
        expect(len(needed)==1,'Use request.inputs=[first,second,...] in displayed order or name a slot explicitly.')
        return {'0':value}
    expect(isinstance(value,dict),'Use a current job, full receipt, or one entry per displayed input.')
    return dict(value)

def slot_value(bench,value,origin):
    """Accept the actual result/receipt. Never resolve a later version by basename."""
    if isinstance(value,str):
        alias=value.removeprefix('/inputs/')
        if re.fullmatch('job_artifact_[0-9a-f]{32}',alias):
            expect(validate_cached_mount(bench,alias,{}),
                   'This handle is not mounted in this workbench. Pass the completed current Job or its receipt directly.')
            return alias
        if not re.fullmatch('[a-f0-9]{24}',value):return value
        value={'job':value}
    if isinstance(value,dict) and 'candidate_id' in value and 'job' not in value:
        expect(ROLE=='reference.kinematics' and set(value)=={'candidate_id'} and
               origin.get('origin_artifact')=='reference.npz','Only a guide slot can take a candidate_id.')
        guide=value['candidate_id']
        expect(isinstance(guide,str) and (guide=='parent' or re.fullmatch(HEX,guide)), 'Use a selected guide ID or parent.')
        bundle=bench.kinematic_inputs(guide)
        expect(bundle.get('compiled_reference.npz',{}).get('sha256'),'No verified reference in the chosen candidate.')
        # Even if another guide is used for the main program, the slot is distinct.
        return 'parent_compiled_reference.npz' if guide=='parent' else 'kinematic_'+guide+'_reference.npz'
    expect(isinstance(value,dict),'Use the current Job or a current handle for this slot.')
    job=value.get('job') or value.get('origin_job')
    expect(isinstance(job,str) and re.fullmatch('[a-f0-9]{24}',job) and
           value.get('origin_job',job)==job,'Use a single completed Job from this owner.')
    folder=bench.job(job)
    expect((folder/'RESULT.json').is_file(),'This Job has no sealed result yet. Continue it with the existing job handle.')
    state=json.loads((folder/'RESULT.json').read_bytes())
    files=state.get('artifact_sha256') or {}
    expect(state.get('status')=='completed' and value.get('status','completed')=='completed' and
           value.get('artifact_sha256',files)==files,'Select a current completed Job with unchanged outputs.')
    named=[value[k] for k in ('artifact','origin_artifact','path') if k in value]
    expect(all(isinstance(v,str)and v for v in named),'Use the sealed output name.')
    names={v.removeprefix('/result/') for v in named}
    expect(len(names)<2,'Conflicting output names.')
    name=next(iter(names),None) or origin.get('origin_artifact')
    if not name and len(files)==1:name=next(iter(files))
    expect(isinstance(name,str) and name in files,
           'Select a sealed output from this Job. Use one returned sealed_artifacts entry when names differ.')
    seal=files[name]
    expect(seal and value.get('sha256',seal)==seal,'This output has a different digest.')
    if 'sealed_artifacts' in value:
        sealed=value['sealed_artifacts']
        expect(isinstance(sealed,list) and any(isinstance(r,dict) and r.get('job')==job and
                  r.get('path')==name and r.get('sha256')==seal for r in sealed),
               'The completed receipt does not attest this output.')
    for key,f in (('request_sha256','REQUEST.json'),('result_sha256','RESULT.json')):
        for field in (key,'origin_'+key):
            if field in value:expect(file_hash(folder/f)==value[field],'Changed Job receipt. Select its exact current output.')
    handle='job_artifact_'+hashlib.sha256((job+'\0'+name+'\0'+seal).encode()).hexdigest()[:32]
    expect(value.get('handle',handle)==handle and value.get('mount_path','/inputs/'+handle)=='/inputs/'+handle,
           'The mount does not name the selected artifact.')
    return bench.mount_artifact(job,name,expected_sha256=seal)['handle']

def validate_cached_mount(bench,key,meta):
    expect(re.fullmatch('job_artifact_[0-9a-f]{32}',key),'Use an existing exact mounted output.')
    root=bench.root/'mounted_artifacts'/key
    if not root.exists() and not root.is_symlink():return False
    try:
        expect(not root.is_symlink() and not any((root/k).is_symlink()for k in ('RECEIPT.json','data')),
               'Select an intact mounted output of this Job.')
        item=json.loads((root/'RECEIPT.json').read_bytes())
        fields=('sha256','origin_job','origin_artifact','origin_request_sha256','origin_result_sha256')
        expect(all(isinstance(item.get(k),str) and item[k] and (not meta.get(k) or meta[k]==item[k])
                   for k in fields),'Retained inputs differ. Select the current result.')
        address='job_artifact_'+hashlib.sha256(('{}\0{}\0{}'.format(item['origin_job'],item['origin_artifact'],item['sha256'])).encode()).hexdigest()[:32]
        expect(address==key and file_hash(root/'data')==item['sha256'],'The mounted output or address changed.')
        try:folder=bench.job(item['origin_job'])
        except ToolFeedbackError:
            # A retained mount with a proved request and result remains independently addressable.
            expect(all(meta.get(k)==item[k]for k in fields),'Use a current Job or a verified retained input.')
        else:
            sealed=(folder/'RESULT.json').read_bytes()
            expect(file_hash(folder/'REQUEST.json')==item['origin_request_sha256']
               and te.digest(sealed)==item['origin_result_sha256'],
               'The selected Job receipt has changed.')
            state=json.loads(sealed)
            expect(state.get('status')=='completed' and
                   (state.get('artifact_sha256')or{}).get(item['origin_artifact'])==item['sha256'],
                   'Select a sealed output from that Job.')
    except (OSError,KeyError,TypeError,AttributeError,ValueError) as exc:
        raise ToolFeedbackError('Cannot verify a retained output. Select an intact signed result.')from exc
    return True

def known_slot(bench,key,meta):
    # A source alias may only be rediscovered in the current owner. No path outside the role.
    job=meta.get('origin_job');path=meta.get('origin_artifact')
    if validate_cached_mount(bench,key,meta):return key
    if not job or not path:return key
    try:folder=bench.job(job)
    except ToolFeedbackError:return key
    if not (folder/'RESULT.json').is_file():return key
    expect(file_hash(folder/'RESULT.json')==meta.get('origin_result_sha256')
           and file_hash(folder/'REQUEST.json')==meta.get('origin_request_sha256'),'Stale prior Job. Use request.inputs to choose its replacement.')
    return slot_value(bench,dict(job=job,path=path,sha256=meta['sha256']),meta)

def binding_notes(spec,text):
    q=spec['request']
    flags=[]
    if re.search(r'\b(?:xmat|xpos|geom_xpos|geom_xmat|geom_bodyid|body_mass|geom_friction)\s*\[\s*\d+|\b(?:body|geom|jnt|actuator)\(\s*\d+',text):
        flags.append('indexed bodies or geometry')
    if re.search(r'\b(?:q|qpos|qvel|ctrl)\s*\[[^\]\n]*[,:]\s*\d+',text):
        flags.append('indexed joint or control channels')
    if re.search(r'\b(?:time_s|time|t|T|clock)\s*[<>=+\-]{1,2}\s*\d+(?:\.\d+)?|\bramp\(\d',text):
        flags.append('fixed source timing')
    if re.search(r"""['"]P[0-9]+['"]""",text):flags.append('named phases')
    note={'check_on_change':flags}
    if q.get('phase_id'):note['tested_phase']=q['phase_id']
    # This fingerprint is a UI hint only. File selection always uses the complete receipts.
    for key in ('compiled_model.mjb','model.mjb','actual_model.mjb'):
        h=q['inputs'].get(key,{}).get('sha256')
        if h:note['tested_model']=h[:12];break
    return note


"""Recognize only archive-backed input checks. A plain literal assertion is a version pin."""
import ast
import re

def selector(code,old):
    # Only a generator selecting the file by its complete SHA. Other uses, even
    # another literal with the same text in a comment, leave the source intact.
    try:
        if code.count(old.encode())!=1:return False
        tree=ast.parse(code)
    except (ValueError,SyntaxError,RecursionError):return False
    for call in ast.walk(tree):
        if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                and call.func.id=='next' and len(call.args)==1 and not call.keywords):continue
        gen=call.args[0]
        if not isinstance(gen,ast.GeneratorExp) or len(gen.generators)!=1:continue
        g=gen.generators[0]
        if not (isinstance(gen.elt,ast.Name) and isinstance(g.target,ast.Name) and gen.elt.id==g.target.id
                and len(g.ifs)==1 and not g.is_async):continue
        name=g.target.id
        cond=ast.unparse(g.ifs[0])
        for module in ("hashlib","__import__('hashlib')"):
            match=f"{module}.sha256({name}.read_bytes()).hexdigest() == {old!r}"
            if cond in (match,name+'.is_file() and '+match):return True
    return False

def input_check(spec,opts,updates):
    # Run for new Library invocations only. Respect overrides, custom scripts and user pins.
    args=opts['argv']; archive=spec['request']; orig=archive['argv']; obj=opts['code_files'][0]
    if (len(orig)<2 or orig[:2]!=args[:2] or orig[0]!='python' or not orig[1].startswith('/code/')
            or len(args)!=len(orig)):return
    script=orig[1][6:]
    if script not in obj.files or len(obj.files)!=1:return
    src=obj.files[script]
    if src!=spec['files'][script]:return
    assets=archive['inputs']
    checks=[]
    if len(args)==5 and re.fullmatch(HEX,orig[4]) and args[4]==orig[4]:
        try: top=ast.parse(src).body
        except (SyntaxError,RecursionError,ValueError):return
        if (ROLE=='reference.kinematics' and orig[2]=='/inputs/compiled_reference.npz'
            and sum(isinstance(t,ast.Assert) and ast.unparse(t.test)==
                "hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest() == sys.argv[3]" for t in top)==1):
            pos=2
        elif (ROLE=='reference.native_operation' and orig[3]=='/inputs/actual_execution.npz'
            and any(isinstance(t,ast.With) and i>0 and ast.unparse(top[i-1])=='model_path, replay_path, expected = sys.argv[1:]'
                    and len(t.items)==1 and ast.unparse(t.items[0])=="open(replay_path, 'rb') as f"
                    and len(t.body)==1 and isinstance(t.body[0],ast.Assert)
                    and ast.unparse(t.body[0].test)=="hashlib.file_digest(f, 'sha256').hexdigest() == expected"
                    for i,t in enumerate(top))):
            pos=3
        else:return
        key=orig[pos][8:]
        if (assets.get(key,{}).get('sha256')==orig[4] and args[pos].startswith('/inputs/')
                and args[pos][8:]==updates.get(key,key)):
            checks.append(dict(kind='argument',slot=pos,expected=orig[4]))
    elif ROLE=='reference.kinematics' and b'.read_bytes()' in src and b'.sha256(' in src:
        digests=re.findall(rb'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])',src)
        if len(digests)!=1:return
        sig=digests[0].decode()
        names=[key for key,m in assets.items() if m.get('sha256')==sig]
        if len(names)!=1 or not selector(src,sig):return
        key=names[0]
        if key!='compiled_reference.npz' and not(key.startswith('job_artifact_')and key in updates):return
        checks.append(dict(kind='selector',mount=updates.get(key,key),expected=sig))
    if len(checks)==1:obj.bound_check=(script,checks[0])

def bind_check(argv,shared,records,scripts,hashes):
    # All requested input identities were validated by the original snapshotter.
    # Clone the script if needed. Never edit a hard link to an old job or the library.
    if not shared or len(argv)<2 or not argv[1].startswith('/code/'):return argv,shared,scripts,hashes
    key=argv[1][6:]; meta=shared.get(key) or {}; witness=meta.get('bound_check')
    if not witness:return argv,shared,scripts,hashes
    expect(key in scripts and hashes and hashes.get(key)==meta.get('sha256') and
           re.fullmatch(HEX,meta.get('sha256') or ''),'The shared script identity changed.')
    old=witness['expected'];arg=witness.get('slot')
    if witness['kind']=='argument':
        expect(len(argv)==5 and arg in (2,3) and argv[4]==old and argv[arg].startswith('/inputs/'),
               'The retained checksum does not match this invocation. Use the original method or explicit arguments.')
        mount=argv[arg][8:]
    else:
        expect(witness['kind']=='selector','Unknown retained input check.')
        mount=witness['mount']
    actual=(records.get(mount) or {}).get('sha256')
    expect(re.fullmatch(HEX,actual or '') and re.fullmatch(HEX,old or ''),'The selected checked input is not mounted.')
    if old==actual:return argv,shared,scripts,hashes
    meta=dict(meta,bound_check=dict(witness,expected=actual))
    if witness['kind']=='argument':
        argv=[*argv[:4],actual]
    else:
        expect(sum(v.get('sha256')==actual for v in records.values())==1,
               'Choose one distinct file for the retained input selector.')
        src=scripts[key].read_bytes()
        expect(te.digest(src)==hashes[key] and selector(src,old),'The retained selector or script identity changed.')
        files,digests=paths({key:src.replace(old.encode(),actual.encode(),1)})
        scripts={**scripts,**files};hashes={**hashes,**digests}
        meta.setdefault('source_sha256',meta['sha256'])
        meta.update(sha256=digests[key],adapted=True)
    return argv,{**shared,key:meta},scripts,hashes


class _ExecutionFiles(dict):
    """Small execution view. The complete, checked source remains editable on reuse."""
    def __init__(self,scripts,keep,hashes,sources):
        # Preserve the exact snapshot for input discovery, edits and continuation.
        super().__init__(scripts)
        self.active=sorted(keep)
        self.pinned=hashes
        self.inspected=[sources[k]for k in self]

def command_sources(argv,scripts,shared,*,explicit=()):
    if (not shared or len(shared)<2 or len(scripts)>48 or any(v.get('bound_check') for v in shared.values())):return scripts
    groups={}
    explicit=set(explicit or ())
    for name,meta in shared.items():
        parent=meta.get('method','')
        if not parent.startswith(('workbench:','task-code:')) or '/' in parent or name not in scripts:return scripts
        groups.setdefault(parent,set()).add(name)
    extras=set().union(*(v for v in groups.values() if len(v)>1))
    if not extras or any(v.suffix!='.py' for v in scripts.values()):return scripts
    if any(s in shared or (s.startswith(('workbench:','task-code:')) and '/'in s) for s in explicit):return scripts
    if any(v.get('selected_file') for v in shared.values()):return scripts
    try:
        sources={};room=256*1024
        for k,v in scripts.items():
            with v.open('rb')as src:sources[k]=src.read(room+1)
            room-=len(sources[k])
            if room<0:return scripts
        required=program_api.python_closure(argv,sources,extras)
    except (OSError,UnicodeError,ValueError,RecursionError,TypeError):return scripts
    if not required:return scripts
    keep=set(scripts)
    for group in groups.values():
        if group&required:keep.difference_update(group-required)
    if keep==set(scripts):return scripts
    checks={k:hashlib.sha256(v).hexdigest() for k,v in sources.items()}
    if any(checks[k]!=v.get('sha256') for k,v in shared.items()):return scripts
    return _ExecutionFiles(scripts,keep,checks,sources)

def scoped_command(command,folder,request):
    """Bind the selected files read-only in bwrap. The original code archive stays intact."""
    names=request.get('execution_code')
    if names is None:return command
    if not (isinstance(names,list)and names and set(names)<request['code'].keys()
         and (request['code'].keys()-set(names))<=request.get('shared_code',{}).keys()
         and all(re.fullmatch('[A-Za-z_][A-Za-z0-9_]*[.]py',n)for n in names)):
        raise ValueError('Invalid execution code selection for this command.')
    code=folder/'code'
    index=command.index(str(code))
    if command[index-1:index+2]!=['--ro-bind',str(code),'/code']or index>=command.index('--'):
        raise ValueError('Incorrect code binding in the sandbox.')
    mount=['--tmpfs','/code']
    for name in names:mount.extend(('--ro-bind',str(relative_path(code,name)),'/code/'+name))
    mount.extend(('--remount-ro','/code'))
    return [*command[:index-1],*mount,*command[index+2:]]

def _anchor_witness(result,bench,q,folder):
    """Report the measured pairs for a failed named anchor. Never select or execute a replacement."""
    argv=q.get('argv')or()
    if (not bench.resolve_input or not q.get('control_parent') or
            not all(argv.count(k)==1 for k in ('--model','--hand-geom','--object-geom','--anchor-s','--motion'))):
        return
    def arg(name):return argv[argv.index(name)+1]
    motion=arg('--motion').removeprefix('/inputs/')
    if not re.fullmatch('probe_[0-9a-f]{20}_[0-9a-f]{64}_poses[.]npz',motion):return
    contact=motion.removesuffix('poses.npz')+'contact_events.npz'
    parent=q['control_parent']
    m=parent['model_handle']
    if (not re.fullmatch(r'(?:compiled|preflight_[0-9a-f]{64}|probe_[0-9a-f]{20}_[0-9a-f]{64})_model[.]mjb',m)
        or arg('--model')!='/inputs/'+m or q['inputs'][m]['sha256']!=parent['model_sha256']):return
    model_path=folder/'inputs'/m
    if file_hash(model_path)!=parent['model_sha256']:return
    # The contact, motion and model have to be siblings of this single sealed probe.
    p=bench.resolve_input(motion);e=bench.resolve_input(contact)
    if not p or not e or p['sha256']!=q['inputs'][motion]['sha256']:return
    if any(not row.get('preflight_id') or row['preflight_id']!=parent.get('preflight_id') or
           row.get('reference_version')!=parent['reference_sha256']for row in (p,e)):return
    probe_model=bench.resolve_input(motion.removesuffix('poses.npz')+'model.mjb')
    if not probe_model or probe_model['sha256']!=parent['model_sha256']:return
    path=Path(e['path'])
    if path.stat().st_size>64*1024*1024 or file_hash(path)!=e['sha256']:return
    import mujoco as mj
    import numpy as np
    from .probe_trace import contacts_at
    model=mj.MjModel.from_binary_path(str(model_path))
    with np.load(path,allow_pickle=False)as src:
        events={k:src[k] for k in ('time_s','sample','normal_force_n','object_geom_id','other_geom_id','object_id')}
    hand=arg('--hand-geom')
    pairs=contacts_at(model,events,float(arg('--anchor-s')),other_geom=hand)
    if file_hash(path)!=e['sha256'] or file_hash(model_path)!=parent['model_sha256']:return
    if not pairs:return
    result['measured_anchor_contacts']=dict(
        hand_geom=hand,requested_object_geom=arg('--object-geom'),time_s=pairs[0]['time_s'],
        events=contact,pairs=[{k:r[k]for k in ('object_id','object_geom','normal_force_n')}for r in pairs[:8]],
        count=len(pairs),scope='Selected probe endpoint, including any trial edits. Recorded normal loads only. Choose the pair. No automatic change.')


