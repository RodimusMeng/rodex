"""Node-local admission checks for durable storage and cgroup memory."""
from pathlib import Path
import json, fcntl, time, os
POOL=Path(__file__).resolve().parent
CONTROL=POOL/'OPERATOR_CAPACITY.json'
def read(p):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return {}
def memory_budget(control=None, *, cgroup=Path('/sys/fs/cgroup')):
    """Estimate safe new-owner admission from the actual container allocation."""
    control=read(CONTROL) if control is None else control
    policy=control.get('memory_admission', {})
    enabled=bool(policy.get('enabled'))
    try:
        current=int((cgroup/'memory.current').read_text().strip())
        limit=int((cgroup/'memory.max').read_text().strip())
        if limit<=0 or current<0:raise ValueError('Invalid memory allocation')
    except (OSError, ValueError):
        return dict(enabled=enabled,available_workers=1000000,
                    state='cgroup_memory_unavailable')
    fraction=float(policy.get('soft_fraction',0.75))
    reserve=int(policy.get('new_owner_reserve_bytes',4*1024**3))
    if not 0<fraction<=1 or reserve<=0:raise ValueError('Invalid memory admission policy')
    soft=int(limit*fraction)
    slots=max(0,(soft-current)//reserve)
    return dict(enabled=enabled,limit_bytes=limit,current_bytes=current,
                soft_limit_bytes=soft,reserve_per_new_owner_bytes=reserve,
                available_workers=slots if enabled else 1000000,
                state='memory_admission_wait' if enabled and slots==0 else 'ready')

# The live monitor and the three existing entrypoints share the same admission witness.
# The reserve is operational data, never part of the agent prompt or a case.
import hashlib, tempfile, errno, runpy
_storage_file=POOL/'storage_pressure.py'
if hashlib.sha256(_storage_file.read_bytes()).hexdigest()!='b2e15849ae6c97ddd7b14caac8afc65550f7eb5b93183d7c381c05f25169b188':
    raise ValueError('Storage guard release has changed')
_space=runpy.run_path(str(_storage_file))
_RESERVE=POOL/_space['NAME']
def storage_ready():
    try:return _space['armed'](_RESERVE)
    except OSError:return False

def _barrier(folder):
    fd=os.open(folder,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def _allocate(f,n):
    # Materialize real blocks. Neither truncate nor df proves the storage pool can write.
    chunk=os.urandom(min(n,4<<20))
    sha=hashlib.sha256()
    while n:
        block=chunk[:n]
        if f.write(block)!=len(block):raise OSError(errno.EIO,'Short storage probe')
        n-=len(block)
        sha.update(block)
    f.flush();os.fsync(f.fileno())
    f.seek(0)
    if hashlib.file_digest(f,'sha256').digest()!=sha.digest():
        raise OSError(errno.EIO,'Storage probe readback mismatch')

def arm_storage(*,first=False):
    """Publish only a fully allocated replacement. A short-lived second file proves headroom."""
    with (POOL/'.rodex-arm.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if storage_ready():return False
        if first:
            if os.path.lexists(_RESERVE):raise ValueError('Reserve already present')
        else:
            with _RESERVE.open('rb')as old:
                if old.read(64)!=_space['HEADER'] or _RESERVE.is_symlink():
                    raise ValueError('Missing or invalid storage reserve')
        n=_space['RESERVE_BYTES']
        with tempfile.TemporaryFile(dir=POOL)as test:
            _allocate(test,2*n)
            if os.fstat(test.fileno()).st_blocks*512<2*n:
                raise OSError(errno.ENOSPC,'Recovery headroom not allocated')
            with tempfile.NamedTemporaryFile(dir=POOL,prefix='.rodex-fill-',delete=False)as f:
                temp=Path(f.name)
                try:
                    _allocate(f,n)
                    f.seek(0);f.write(_space['HEADER']);f.flush();os.fsync(f.fileno())
                    if not _space['armed'](temp):raise OSError(errno.ENOSPC,'Commit reserve not allocated')
                    with temp.open('rb')as final:
                        if final.read(len(_space['HEADER']))!=_space['HEADER']:
                            raise OSError(errno.EIO,'Reserve identity readback failed')
                    os.replace(temp,_RESERVE)
                    _barrier(POOL)
                finally:temp.unlink(missing_ok=True)
        return True

def storage_snapshot():
    # Called only from the existing resource sampler, not on every model request.
    info=dict(at=time.time(),probe_bytes=4<<20,ready=storage_ready())
    try:
        st=os.statvfs(POOL)
        info['filesystem_available_bytes']=st.f_bavail*st.f_frsize
        info['reserve_bytes']=_RESERVE.lstat().st_size
        with tempfile.TemporaryFile(dir=POOL)as probe:_allocate(probe,info['probe_bytes'])
        info['write_verified']=True
        if not info['ready'] and time.time()-_RESERVE.lstat().st_mtime>=300:
            if time.time()-(POOL/'.rodex-arm.lock').stat().st_mtime>=300:
                os.utime(POOL/'.rodex-arm.lock',None)
                info['restored']=arm_storage()
    except OSError as exc:
        info.update(error=exc.errno,write_verified=False)
        if exc.errno in _space['CAPACITY_ERRORS'] and storage_ready():
            info['reserve_released']=_space['release'](_RESERVE)
    info.update(ready=storage_ready(),armed_bytes=_space['RESERVE_BYTES'] if storage_ready() else 0)
    return info

