import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/spider'
VENDOR = ROOT / 'third_party/spider'

def atomic_text(path, text):
    """Commit a text artifact and its rename before acknowledging the write."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,
                prefix=path.name+'.',suffix='.partial',delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(text);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        descriptor=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()


def dump(path, data):
    atomic_text(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def _file_identity(path):
    return _stat_identity(path.stat())


def _stat_identity(s):
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


class _DigestMetadataChanged(ValueError):
    def __init__(self, path, value, observed):
        super().__init__('Bound input changed while hashing: '+str(path))
        self.value = value
        self.observed = observed


def _hash_at_identity(path, identity):
    # Hash only the opened inode that was selected, even if a directory
    # or link changes and changes back during the read.
    with path.open('rb') as source:
        opened = os.fstat(source.fileno())
        if (opened.st_dev, opened.st_ino) != identity[:2]:
            raise ValueError('Bound input changed before hashing: '+str(path))
        value = hashlib.file_digest(source, 'sha256').hexdigest()
    observed = _file_identity(path)
    if observed != identity:
        raise _DigestMetadataChanged(path, value, observed)
    return value


_verified_digest = lru_cache(maxsize=8192)(_hash_at_identity)


def _digest_target(supplied):
    if hasattr(os, 'O_PATH'):
        try:
            selected = supplied.stat()
        except OSError:
            selected = None
        if selected is not None and stat.S_ISREG(selected.st_mode):
            if supplied.is_absolute() and '..' not in supplied.parts and os.access in os.supports_effective_ids:
                fd = os.open(supplied, os.O_PATH | os.O_CLOEXEC)
                try:
                    if not os.path.samestat(selected, os.fstat(fd)):
                        raise ValueError('Bound input changed while opening: '+str(supplied))
                    # O_PATH verifies traversal only. Cache hits also require
                    # read permission on the pinned file and its supplied path.
                    proc = '/proc/self/fd/'+str(fd)
                    try:
                        name = os.readlink(proc)
                        target = Path(name)
                        if (target.is_absolute() and not name.endswith(' (deleted)')
                                and os.path.samestat(selected, target.stat())
                                and os.access(proc, os.R_OK, effective_ids=True)
                                and os.access(supplied, os.R_OK, effective_ids=True)):
                            return target, _stat_identity(selected)
                    except OSError:
                        pass
                finally:
                    os.close(fd)
            # Unavailable procfs, denied or unsupported access checks and
            # relative paths must still prove readability before a cache hit.
            with supplied.open('rb') as source:
                if not os.path.samestat(selected, os.fstat(source.fileno())):
                    raise ValueError('Bound input changed while opening: '+str(supplied))
    # Preserve strict resolution for relative paths, missing procfs,
    # non-regular inputs, and platforms without Linux descriptor paths.
    target = supplied.resolve(strict=True)
    return target, _file_identity(target)


def verified_digest(path):
    # Hash immutable model/sensor bytes once per process/version. Replacement,
    # in-place edits and mtime-preserving writes invalidate the inode/ctime key.
    # Never hold a scarce GPU merely to reread many GB of unchanged weights.
    supplied=Path(path)
    path, identity = _digest_target(supplied)
    # Server filesystems can coalesce several writes into one ctime tick.
    # Newly written inputs are always read, rather than trusting such a key.
    try:
        if time.time_ns()-identity[-1]<2_000_000_000:
            value = _hash_at_identity(path, identity)
        else:
            value = _verified_digest(path, identity)
    except _DigestMetadataChanged as changed:
        # Publishing another hardlink to an immutable model advances only ctime.
        # Verify its bytes a second time under the new identity before accepting.
        if changed.observed[:-1] != identity[:-1]:
            raise
        confirmed = _hash_at_identity(path, changed.observed)
        if confirmed != changed.value:
            raise
        identity = changed.observed
        value = confirmed
    if _file_identity(supplied) != identity:
        raise ValueError(f"Bound input changed during verification: {supplied}")
    return value


def copy_frozen_model_artifact(source, target):
    """Reuse an immutable compiled model; copy every writable state file."""
    source, target = Path(source), Path(target)
    if source.name != 'model.mjb':
        return shutil.copy2(source, target)
    if os.path.lexists(target):
        raise FileExistsError(target)
    try:
        os.link(source.resolve(strict=True), target)
    except FileExistsError:
        raise
    except OSError:
        # A different device or a filesystem lacking links still gets a full copy.
        return shutil.copy2(source, target)
    return str(target)


def assert_resume_request(output, episode_id, mode, seed, spec, device=None):
    """A completed result is reusable only for the identical requested experiment."""
    output=Path(output)
    path=output/'record.json'
    if not path.exists(): return
    record=json.loads(path.read_text())
    if record.get('status')!='complete': return
    requested={'episode_id':episode_id,'mode':mode,'seed':seed}
    if device is not None:requested['device']=device
    mismatch=[k for k,v in requested.items() if record.get(k)!=v]
    saved=output/'task_spec.json'
    if not saved.exists() or json.loads(saved.read_text())!=spec: mismatch.append('task_spec')
    if mismatch:
        raise ValueError('Completed candidate request changed ('+', '.join(mismatch)+'); use a new output directory')

def cohort_path():
    selected=os.environ.get('RETARGET_COHORT')
    if not selected:return DATA/'subset.json'
    path=Path(selected)
    return path if path.is_absolute() else ROOT/path

def episodes():
    return json.loads(cohort_path().read_text())['episodes']

def episode(eid):
    return next(e for e in episodes() if e['episode_id']==eid)

def code_version():
    src={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))}
    result={'source_files':src,'source_sha256':hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest()}
    result['spider_commit']=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    return result

def configure():
    import sys
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('OMP_NUM_THREADS','2')
    sys.path.insert(0,str(VENDOR))
