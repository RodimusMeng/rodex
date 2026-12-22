"""Bounded process-local cache of identical sealed dispatch image bytes."""
import base64
import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
import time

_LIMIT = 16 * 1024 * 1024
_cache = OrderedDict()
_used = 0
_lock = Lock()



from contextvars import ContextVar

_touched = ContextVar('sealed_role_pixels', default=None)


class _RoleEntries(set):
    def __init__(self):
        super().__init__()
        self.pairs = {}


def role_pairs():
    scope = _touched.get()
    return scope.pairs if scope is not None else None


def begin_image_scope():
    """Tag only cache entries used by this role, including nested roles."""
    return _touched.set(_RoleEntries())


def _mark_used(key):
    seen = _touched.get()
    if seen is not None:
        seen.add(key)


def release_payloads(retain=()):
    """Drop unneeded base64 bytes after receipt. Does not change wire history or files."""
    global _used
    touched = _touched.get()
    if not touched:
        return
    with _lock:
        for key in tuple(touched):
            row = _cache.get(key)
            if row is None:
                touched.discard(key)
            elif row[0] not in retain:
                _used -= len(_cache.pop(key)[1])
                touched.discard(key)


def end_image_scope(token):
    try:
        release_payloads()
    finally:
        _touched.reset(token)



def _stamp(s):
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def image_payload(path):
    """Return identical wire data and SHA, rechecking file identity on every use."""
    global _used
    path=Path(path)
    before=_stamp(path.stat())
    # Use the same fresh-file rule as verified_digest on shared filesystems.
    seal_age_ok = time.time_ns()-before[-1] >= 2_000_000_000
    with _lock:
        row=_cache.get(before) if seal_age_ok else None
        if row is not None:
            _mark_used(before)
            _cache.move_to_end(before)
            return row
    with path.open('rb') as stream:
        opened=_stamp(os.fstat(stream.fileno()))
        data=stream.read()
        if opened!=_stamp(os.fstat(stream.fileno())) or opened!=before:
            raise ValueError('Image evidence changed during read')
    if _stamp(path.stat())!=before:
        raise ValueError('Image evidence changed before dispatch')
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        mime='image/png'
    elif data.startswith(b'\xff\xd8\xff'):
        mime='image/jpeg'
    else:
        raise ValueError('Image must contain PNG or JPEG bytes')
    row=(hashlib.sha256(data).hexdigest(),'data:'+mime+';base64,'+base64.b64encode(data).decode('ascii'))
    size=len(row[1])
    if seal_age_ok and size<=_LIMIT:
        with _lock:
            prior=_cache.pop(before,None)
            if prior is not None:_used-=len(prior[1])
            while _cache and _used+size>_LIMIT:
                _used-=len(_cache.popitem(last=False)[1][1])
            _mark_used(before)
            _cache[before]=row
            _used+=size
    return row
