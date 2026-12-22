"""Immutable case-local blobs. Per-job handle remains a read-only link."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from agent_retarget.common import atomic_text
from .program import ToolFeedbackError


def identity(path):
    s=path.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode,s.st_nlink]


def hash_bytes(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def mount_content(root,source,target,signature):
    """Reuse verified immutable content. Only the store changes link count.

    Old cache files are verified before adoption. A missing/stale identity is
    hashed, including mode/mtime/ctime changes; no assumption about file name
    alone. Source digest is validated by caller. Never bind a mutable source
    directly. A receipt is observational and recoverable after interrupted writes.
    """
    root,source,target=map(Path,(root,source,target))
    if len(signature)!=64 or any(c not in '0123456789abcdef' for c in signature):
        raise ValueError('Invalid input content digest')
    root.mkdir(parents=True,exist_ok=True)
    meta=root/'.receipts';meta.mkdir(exist_ok=True)
    cache=root/signature
    stamp=meta/(signature+'.json')
    lock=meta/(signature+'.lock')
    with lock.open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        verified=False
        if cache.is_file() and not cache.is_symlink():
            before=identity(cache)
            try:prior=json.loads(stamp.read_bytes())
            except (OSError,ValueError):prior={}
            if prior.get('identity')==before and prior.get('sha256')==signature and before[5]&0o222==0:
                verified=True
            else:
                verified=hash_bytes(cache)==signature and identity(cache)==before
                # Never chmod an inherited cache inode. It may also be a signed parent.
                # Only store-created read-only files qualify for the receipt fast path.
        if not verified:
            with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:temp=Path(f.name)
            try:
                shutil.copyfile(source,temp)
                if hash_bytes(temp)!=signature:
                    raise ToolFeedbackError('A selected input changed while being copied. Refresh its current handle.')
                temp.chmod(0o444)
                temp.replace(cache)
            finally:temp.unlink(missing_ok=True)
        a=identity(cache)
        if not verified:
            from .sealed_workbench import note_new_input
            note_new_input(cache, a[0], a[1])
        target.parent.mkdir(parents=True,exist_ok=True)
        from .sealed_workbench import link_payload, copy_checked
        if not link_payload(cache,target):
            copy_checked(cache,target,signature,hash_bytes)
            return dict(sha256=signature,bytes=a[2])
        b=identity(cache)
        if b[:4]!=a[:4] or b[5]!=a[5] or b[6]!=a[6]+1 or identity(target)!=b:
            # A concurrent publisher outside this store or a changed file must
            # be validated rather than trusting a link-count transition.
            if hash_bytes(target)!=signature:
                target.unlink(missing_ok=True)
                raise ToolFeedbackError('Stored input changed while mounting.')
            b=identity(cache)
        # Failure to persist the optimization is recoverable by re-hashing.
        try:atomic_text(stamp,json.dumps(dict(sha256=signature,identity=b))+'\n')
        except OSError:pass
        return dict(sha256=signature,bytes=b[2])


def bound_source_digest(root,source,expected,verify):
    """Persistent per-case metadata for explicitly sealed source bytes."""
    import time
    source=Path(source).resolve(strict=True)
    if expected is None:
        return verify(source)
    root=Path(root)/'.sources'
    root.mkdir(parents=True,exist_ok=True)
    name=hashlib.sha256(str(source).encode()).hexdigest()+'.json'
    record=root/name
    before=identity(source)
    # Fresh PFS metadata is reverified; never assume that declared bytes exist.
    if time.time_ns()-before[4]>=2_000_000_000:
        try:old=json.loads(record.read_bytes())
        except (OSError,ValueError):old={}
        if old.get('sha256')==expected and old.get('identity')==before:
            return expected
    value=verify(source)
    after=identity(source)
    if value==expected and after==before:
        try:atomic_text(record,json.dumps(dict(sha256=value,identity=after))+'\n')
        except OSError:pass
    return value
