"""Case-local snapshot storage. All caller evidence checks and handles stay in place."""
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from .program import ToolFeedbackError

_SOFT = {errno.EACCES, errno.EMLINK, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV, errno.ENOSYS}
def _stable(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_mode, s.st_uid, s.st_gid)

def _bytes(p):
    if p.is_symlink():
        raise ValueError('indirect receipt')
    return p.read_bytes()

def stable_digest(src, expected, digest, before):
    try:
        return digest(src)
    except ValueError:
        # A simultaneous hardlink advances ctime. Never waive content verification.
        if (not expected or before is None or before.st_nlink==src.lstat().st_nlink
                or not stat.S_ISREG(before.st_mode)):
            raise
        for _ in range(2):
            with src.open('rb') as f:
                if _stable(os.fstat(f.fileno()))!=_stable(before):
                    raise
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                    raise
            if _stable(src.lstat())!=_stable(before):
                raise
        return expected

def possible(root,src):
    return (src.name in ('reference.npz','execution.npz','DRAFT_RESPONSE.npz',
                         'poses.npz','contact_events.npz','result.json')
            or (src.name=='data' and src.is_relative_to(root/'mounted_artifacts'))
            or src.is_relative_to(root/'jobs') or src.is_relative_to(root/'workflows'))


def _sealed_mount(root, src, parts, sig):
    """A previous mount is an immutable alias only when still attached to its sealed output."""
    if len(parts)!=3 or parts[0]!='mounted_artifacts' or parts[2]!='data':
        return False
    receipt=json.loads(_bytes(src.parent/'RECEIPT.json'))
    if (not isinstance(receipt,dict) or receipt.get('sha256')!=sig
            or receipt.get('bytes')!=src.lstat().st_size):
        return False
    job,name=receipt.get('origin_job'),receipt.get('origin_artifact')
    if (not isinstance(job,str) or not re.fullmatch('[0-9a-f]{24}',job)
            or not isinstance(name,str) or not name or Path(name).is_absolute()
            or '..' in Path(name).parts or Path(name).as_posix()!=name):
        return False
    alias=hashlib.sha256(f'{job}\0{name}\0{sig}'.encode()).hexdigest()[:32]
    if parts[1]!='job_artifact_'+alias:
        return False
    folder=root/'jobs'/job
    artifact=folder/'artifacts'/name
    if (artifact.resolve(strict=True)!=artifact or not stat.S_ISREG(artifact.lstat().st_mode)
            or not artifact.samefile(src)):
        return False
    result=_bytes(folder/'RESULT.json')
    if (hashlib.sha256(result).hexdigest()!=receipt.get('origin_result_sha256') or
            hashlib.sha256(_bytes(folder/'REQUEST.json')).hexdigest()!=receipt.get('origin_request_sha256')):
        return False
    record=json.loads(result)
    return (isinstance(record,dict) and (record.get('status')=='completed' or (
            record.get('status')=='no_feasible_solution' and name=='no_feasible_solution.json'))
            and isinstance(record.get('artifact_sha256'),dict)
            and record['artifact_sha256'].get(name)==sig)


def _sealed(root, src, sig):
    """A digest alone does not confer immutability. Follow seals inside this cycle."""
    if root.name!='workbench' or root.parent.name!='session':
        return False
    if src.is_relative_to(root):
        parts=src.relative_to(root).parts
        if parts and parts[0]=='mounted_artifacts':
            return _sealed_mount(root, src, parts, sig)
        if (len(parts)<4 or parts[0] not in ('jobs','workflows') or
                parts[2] not in ('inputs','code','artifacts') or '..' in parts):
            return False
        folder=root/parts[0]/parts[1]
        result=json.loads(_bytes(folder/'RESULT.json'))
        if result['status']=='no_feasible_solution':
            return (parts[0]=='jobs' and parts[2:]==('artifacts','no_feasible_solution.json')
                    and result['artifact_sha256'][parts[3]]==sig)
        if result['status'] not in ('completed','failed','timed_out','needs_attention','succeeded'):
            return False
        name='/'.join(parts[3:])
        if parts[2]=='artifacts':
            return parts[0]=='jobs' and result['artifact_sha256'][name]==sig
        row=json.loads(_bytes(folder/'REQUEST.json'))[parts[2]][name]
        return row['sha256']==sig and row['bytes']==src.stat().st_size
    cycle=root.parent.parent
    if cycle.name!='operation_cycle' or not src.is_relative_to(cycle):
        return False
    r=src.relative_to(cycle).parts
    if len(r) not in (3,4,5) or not re.fullmatch('[a-f0-9]{64}',r[1]):
        return False
    home=cycle/r[0]/r[1]
    if r[0]=='draft_diagnostics' and len(r)==3 and r[2] in ('execution.npz','DRAFT_RESPONSE.npz'):
        seal=json.loads(_bytes(home/'DRAFT_INPUT.json'))
        raw=_bytes(home/'EXECUTION.json')
        info=json.loads(raw)
        return (seal['report']==hashlib.sha256(raw).hexdigest()
                and info['independently_replayed'] is False and info['input_sha256'][r[2]]==sig)
    if r[0]!='preflight':
        return False
    if r[2:]!=('prepared','reference.npz') and not (
            len(r)==5 and r[2]=='control_windows' and re.fullmatch('[a-f0-9]{64}',r[3])
            and r[4] in ('poses.npz','contact_events.npz','result.json')):
        return False
    pf=json.loads(_bytes(home/'PREFLIGHT.json'))
    if pf['id']!=r[1] or pf['candidate']['prepared']!=str(home/'prepared'):
        return False
    if len(r)==4:
        return (pf['candidate']['reference_version']==sig and
                pf['trial_inputs'][src.name]==dict(path=str(src),sha256=sig))
    report=src.parent/'result.json'
    sealed=json.loads(_bytes(src.parent/'completed.json'))
    if sealed['path']!=str(report):
        return False
    if src==report:
        return sealed['sha256']==sig
    data=_bytes(report)
    if hashlib.sha256(data).hexdigest()!=sealed['sha256']:
        return False
    item=json.loads(data)['visual_state' if src.name=='poses.npz' else 'contact_events']
    return (item['path']==str(src) and item['sha256']==sig and
            item['model_sha256']==pf['trial_inputs']['model.mjb']['sha256'])

def link_payload(src, dst):
    """Return False only when a private copy is needed. Never overwrite a target."""
    src,dst=Path(src),Path(dst)
    st=src.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink>=24000:
        return False
    try:
        os.link(src,dst,follow_symlinks=False)
    except OSError as e:
        if e.errno in _SOFT:
            return False
        raise
    try:
        if _stable(st)!=_stable(dst.lstat()) or _stable(st)!=_stable(src.lstat()):
            raise ToolFeedbackError('Input identity changed during snapshot.')
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return True

def direct(root, src, dst, sig, before):
    try:
        if not _sealed(root,src,sig) or src.resolve(strict=True)!=src:
            return False
    except (OSError,KeyError,IndexError,TypeError,ValueError,RuntimeError):
        return False
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not link_payload(src,dst):
        return False
    if _stable(dst.lstat())!=_stable(before):
        dst.unlink(missing_ok=True)
        raise ToolFeedbackError('Input changed after its digest was read.')
    return True

def copy_checked(src, dst, sig, digest):
    with Path(src).open('rb') as s, Path(dst).open('xb') as t:
        try:
            shutil.copyfileobj(s,t,1024*1024)
            t.flush()
            if digest(dst)!=sig:
                raise ToolFeedbackError('Input changed while staging.')
        except BaseException:
            Path(dst).unlink(missing_ok=True)
            raise

def cached(root, src, dst, sig, digest):
    """Serialize cold publication only. No per-handle metadata or background job."""
    if not re.fullmatch('[0-9a-f]{64}',sig):
        raise ValueError('Invalid content signature')
    cache=root/sig
    root.mkdir(exist_ok=True)
    if root.is_symlink():
        raise ValueError('Indirect input cache')
    dst.parent.mkdir(parents=True,exist_ok=True)
    def present():
        if cache.is_symlink() or not cache.is_file():
            return False
        before=cache.lstat()
        if stable_digest(cache,sig,digest,before)!=sig or _stable(cache.lstat())!=_stable(before):
            return False
        if not link_payload(cache,dst):
            copy_checked(cache,dst,sig,digest)
        elif _stable(before)!=_stable(dst.lstat()):
            dst.unlink(missing_ok=True)
            return False
        return True
    def hit():
        try:
            return present()
        except FileNotFoundError:
            if os.path.lexists(dst):
                raise
            return False
    if not hit():
        guard=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            fcntl.flock(guard,fcntl.LOCK_EX)
            if not hit():
                with tempfile.NamedTemporaryFile(dir=root,delete=False) as out:
                    tmp=Path(out.name)
                    prepared_stat = os.fstat(out.fileno())
                try:
                    shutil.copyfile(src,tmp)
                    if digest(tmp)!=sig:
                        raise ToolFeedbackError('Input changed while staging.')
                    if not link_payload(tmp,dst):
                        # No alias can consume this cache object. Preserve only the verified job snapshot.
                        copy_checked(tmp,dst,sig,digest)
                        return dict(sha256=sig,bytes=dst.stat().st_size)
                    try:
                        tmp.replace(cache)
                        note_new_input(cache, prepared_stat.st_dev, prepared_stat.st_ino)
                    except BaseException:
                        dst.unlink(missing_ok=True)
                        raise
                finally:
                    tmp.unlink(missing_ok=True)
        finally:
            os.close(guard)
    return dict(sha256=sig,bytes=dst.stat().st_size)

def closed_workflow(root, parts):
    try:
        receipt=json.loads((root/'workflows'/parts[1]/'RESULT.json').read_bytes())
        return isinstance(receipt,dict) and receipt.get('status') in ('completed','needs_attention','succeeded','failed','timed_out')
    except (OSError,ValueError):
        return False

def restore_payload(source, target, sig, shared, digest):
    """Share only verified snapshots. Preserve separate ACLs, owners and timestamps."""
    src=Path(source)
    st=src.lstat()
    key=(sig,st.st_size,st.st_mode,st.st_uid,st.st_gid,st.st_mtime_ns)
    canonical=shared.get(key)
    if canonical and canonical[0]!=src:
        path,old=canonical
        if _stable(path.lstat())==_stable(old):
            if (st.st_dev,st.st_ino)==(old.st_dev,old.st_ino):
                return link_payload(path,target)
            try:
                def attrs(p):
                    return {k:os.getxattr(p,k) for k in os.listxattr(p)}
                if attrs(src)==attrs(path) and link_payload(path,target):
                    return True
            except OSError:
                pass
    if link_payload(src,target):
        shared[key]=(src,st)
        return True
    # Further copies in a new filesystem or above the link limit reuse a local inode.
    shutil.copy2(src,target)
    if digest(target)!=sig:
        raise ValueError('Retained workbench input changed during copy')
    shared[key]=(Path(target),Path(target).stat())
    return True


from contextvars import ContextVar as _BindContext
_preparing = _BindContext("workbench_new_inputs", default=None)


def begin_inputs():
    return _preparing.set({})


def end_inputs(token):
    _preparing.reset(token)


def note_new_input(cache, device, number):
    current = _preparing.get()
    if current is not None:
        current[(device, number)] = Path(cache)


def discard_private_inputs(workbench, staging):
    """After a preparation failure, remove only cache aliases exclusively held by this staging tree.
    Successful jobs, mounted results, workflows and evidence remain untouched. No scan on success.
    """
    created = _preparing.get()
    if not created:
        return
    root = Path(workbench)
    cache = root/'input_cache'
    files = {}
    try:
        if (root.name != 'workbench' or not staging.is_relative_to(root)
                or '..' in staging.parts or staging == root
                or staging.resolve(strict=True) != staging or cache.resolve(strict=True) != cache):
            return
        rel = staging.relative_to(root).parts
        if not ((len(rel)==2 and rel[0]=='jobs' and re.fullmatch('[a-f0-9]{24}',rel[1])
                 and not os.path.lexists(staging/'REQUEST.json'))
                or (len(rel)==2 and rel[0]=='mounted_artifacts' and rel[1].startswith('tmp'))
                or (len(rel)==3 and rel[0]=='workflows' and rel[1].startswith('.prepare-') and rel[2]=='workflow')):
            return
        # This tree is private and has never been dispatched. A single input may have several aliases.
        for path in staging.rglob('*'):
            st = path.lstat()
            if stat.S_ISREG(st.st_mode) and st.st_nlink>1:
                key = (st.st_dev, st.st_ino)
                if key in created:
                    files.setdefault(key, []).append(path)
        if not files:
            return
        guard=os.open(cache,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            fcntl.flock(guard,fcntl.LOCK_EX)
            for key, paths in files.items():
                st = paths[0].lstat()
                if st.st_nlink!=len(paths)+1 or (st.st_dev,st.st_ino)!=key:
                    continue
                with paths[0].open('rb') as stream:
                    sig = hashlib.file_digest(stream,'sha256').hexdigest()
                if created[key] != cache/sig:
                    continue
                lock = None
                try:
                    # Some parents use an independent per-digest read-only store.
                    # Never retract its cache entry while a reader holds the corresponding lock.
                    if os.path.lexists(cache/'.receipts'):
                        meta = cache/'.receipts'
                        if meta.is_symlink():
                            continue
                        lock = os.open(meta/(sig+'.lock'),os.O_RDONLY|os.O_NOFOLLOW)
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    other = os.stat(sig,dir_fd=guard,follow_symlinks=False)
                    if (stat.S_ISREG(other.st_mode) and _stable(other)==_stable(st)
                            and other.st_nlink==len(paths)+1 and all(_stable(p.lstat())==_stable(other) for p in paths)):
                        os.unlink(sig,dir_fd=guard)
                except (FileNotFoundError, BlockingIOError):
                    continue
                finally:
                    if lock is not None:
                        os.close(lock)
        finally:
            os.close(guard)
    except OSError:
        # Preserve the original failure. A later explicit maintenance pass can inspect an orphan.
        return


def _private_regular(path):
    attrs = path.lstat()
    if (not stat.S_ISREG(attrs.st_mode) or attrs.st_uid != os.geteuid()
            or attrs.st_mode & 0o022 or not path.is_absolute()
            or path.resolve(strict=True) != path or os.listxattr(path)):
        raise ValueError("This file must remain independent")
    return attrs


def _stamp(asset):
    return _stable(asset)+(asset.st_ctime_ns,asset.st_nlink)


def snapshot_before_validation(p):
    """A short-lived guard around the original source and candidate digest calculations."""
    try:
        return _stamp(p.lstat())
    except (ValueError,OSError,AttributeError):
        return None


def _coalesce_verified(source, prepared, checks):
    """Both references must have passed their existing checks without a single metadata change."""
    before = _private_regular(source)
    current = _private_regular(prepared)
    if (checks != (_stamp(before), _stamp(current))
            or current.st_nlink != 1 or before.st_dev != current.st_dev
            or (before.st_size,before.st_mode,before.st_uid,before.st_gid) !=
               (current.st_size,current.st_mode,current.st_uid,current.st_gid)):
        return False
    # A unique sibling avoids unlinking an existing name, including after a failed rename.
    import uuid
    tmp = prepared.with_name('.frozen-'+uuid.uuid4().hex)
    if not link_payload(source, tmp):
        return False
    try:
        if (_stable(tmp.lstat())!=_stable(before) or _stable(source.lstat())!=_stable(before)
                or _stamp(prepared.lstat())!=checks[1] or prepared.lstat().st_nlink!=1):
            return False
        os.replace(tmp, prepared)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def stage_reference(workbench, source, prepared, signature):
    """Only an already sealed job output in this owner's workbench may replace the old copy2."""
    import shutil
    root = Path(workbench.root)
    source, prepared = Path(source), Path(prepared)
    if os.path.lexists(prepared):
        raise FileExistsError(prepared)
    try:
        matched = (root.parent.parent.name=='kinematic_owner'
                   and prepared==root.parent.parent/'candidates'/signature/'reference.npz'
                   and prepared.parent.resolve(strict=True)==prepared.parent
                   and source.is_relative_to(root/'jobs')
                   and source.relative_to(root).parts[2:3]==('artifacts',))
        if matched and direct(root,source,prepared,signature,_private_regular(source)):
            return
    except (OSError,ValueError,IndexError):
        if os.path.lexists(prepared):
            raise
    shutil.copy2(source,prepared)


def share_reset_reference(candidates, source, prepared, signature, confirmed, checks):
    """An independently written hand reset may share only an identical, complete guide."""
    try:
        source, prepared, candidates = map(Path,(source, prepared, candidates))
        base = candidates.parent
        if (signature!=confirmed or not re.fullmatch('[a-f0-9]{64}',signature) or base.name!='kinematic_owner' or candidates.name!='candidates'
                or prepared.name!='reference.npz' or prepared.parent.name!='prepared'
                or not prepared.parent.parent.name.startswith('.hand_reset_')
                or prepared.parent.parent.parent!=candidates):
            return False
        bench = base/'session'/'workbench'
        if not (source==candidates/signature/'reference.npz' or
                (source.is_relative_to(bench/'jobs') and source.relative_to(bench).parts[2:3]==('artifacts',)
                 and _sealed(bench,source,signature))):
            return False
        return _coalesce_verified(source,prepared,checks)
    except (OSError,ValueError,TypeError,KeyError,IndexError,ToolFeedbackError):
        return False


def share_scene_source(owner, old_scene, scene, parent_record, checks):
    """Only after the original two validators and the durable revision receipt succeed.
    On failure the independently written archive stays available at its original path.
    """
    try:
        owner, old_scene, scene = map(Path,(owner,old_scene,scene))
        if (not checks[0] or not checks[1] or owner.name!='scene_completion'
                or scene==old_scene or not owner.is_absolute()
                or any(t.parent.parent!=owner or t.name!='scene' or
                       not re.fullmatch('native_revision_[0-9a-f]{20}',t.parent.name)
                       for t in (old_scene,scene))):
            return False
        source = old_scene/'CANONICAL_SOURCE.npz'
        prepared = scene/source.name
        for t in (old_scene,scene):
            rev=t.parent/'REVISION.json'
            if rev.is_symlink() or not rev.is_file():
                return False
        # The parent was checked by source.verify_inputs. prepare_provided checked the
        # annotated manifest and published a second digest of each scene input.
        child = json.loads(_bytes(scene.parent/'provided_reference/source/SOURCE.json'))
        for t, rec in ((old_scene,parent_record),(scene,child)):
            if (rec['source_kind']!='provided_human_reference' or rec['scene']!=str(t)
                    or rec['provider']['annotated_preparation']!=str(t.parent/'PROVIDED.json')):
                return False
        sig = parent_record['input_sha256'][str(source)]
        if (not re.fullmatch('[0-9a-f]{64}',sig) or child['input_sha256'][str(prepared)]!=sig
                or parent_record['object_ids']!=child['object_ids']):
            return False
        return _coalesce_verified(source,prepared,checks)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError,ToolFeedbackError):
        return False


def intact_origin_input(workbench, src, signature, digest, size=None):
    """Resolve one *truncated* private scene input to its exact original job.

    Never replace the source, grant status, recover results or guess from a name.
    Called on a mismatch only. No scans or cross-stage lookup.
    """
    try:
        root = Path(workbench)
        src = Path(src)
        if (not isinstance(signature, str) or not re.fullmatch('[a-f0-9]{64}', signature)
                or not root.is_absolute() or src.resolve(strict=True) != src
                or root.name != 'workbench' or root.parent.name != 'session'
                or not re.fullmatch('owner_rollback_[a-f0-9]{12}_[a-f0-9]{12}', root.parents[1].name)
                or root.parents[2].name != 'scene_completion'):
            return None
        rel = src.relative_to(root)
        fields = rel.parts
        if (len(fields) != 4 or fields[0] != 'jobs' or fields[2] != 'inputs'
                or not re.fullmatch('[a-f0-9]{24}', fields[1])
                or not re.fullmatch('[a-zA-Z0-9._:+-]+', fields[3])):
            return None
        folder = src.parent.parent
        req, result = (_bytes(folder/k) for k in ('REQUEST.json','RESULT.json'))
        status = json.loads(result)['status']
        q = json.loads(req)
        record = q['inputs'][src.name]
        n = record['bytes']
        short = src.lstat()
        if (status not in ('completed', 'failed', 'timed_out', 'missing_result', 'infrastructure_error')
                or type(n) is not int or n <= short.st_size
                or (size is not None and n != size) or not stat.S_ISREG(short.st_mode)
                or record['sha256'] != signature):
            return None
        work = Path(q['work'])
        anchor = work.parent
        if (work.name != 'files' or anchor.name != 'workbench' or anchor.parent.name != 'session'
                or anchor == root):
            return None
        lineage = root.parents[2]
        if anchor.parents[1] != lineage and not (
                re.fullmatch('owner_rollback_[a-f0-9]{12}_[a-f0-9]{12}', anchor.parents[1].name)
                and anchor.parents[2] == lineage):
            return None
        origin = anchor / rel
        job = origin.parent.parent
        if origin.resolve(strict=True) != origin:
            return None
        real = origin.lstat()
        if (not stat.S_ISREG(real.st_mode) or real.st_uid != short.st_uid or real.st_size != n
                or _bytes(job/'REQUEST.json') != req or _bytes(job/'RESULT.json') != result):
            return None
        # An unrelated edit (even a shorter one) is not a quota interruption.
        with src.open('rb') as a, origin.open('rb') as b:
            while block := a.read(1048576):
                if block != b.read(len(block)):
                    return None
        if (stable_digest(origin, signature, digest, real) != signature
                or _stable(origin.lstat()) != _stable(real) or _stable(src.lstat()) != _stable(short)
                or _bytes(folder/'REQUEST.json') != req or _bytes(folder/'RESULT.json') != result
                or _bytes(job/'REQUEST.json') != req or _bytes(job/'RESULT.json') != result):
            return None
        return origin, real
    except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError, RuntimeError):
        return None

