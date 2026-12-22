"""One verified offset index per unchanged legacy archive, shared across workers."""
from agent_retarget.site_config import ROOT as _rodex_root
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from collections.abc import Sequence

BUFFER = 2**20
ROOT = _rodex_root
DEFAULT_CACHE = ROOT/'infra/releases/contact_indexes'


def stamp(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _build(path, identity):
    scanner = ct.CDLL(str(Path(__file__).resolve().parents[3]/'bin/contact_json_index.so')).scan
    scanner.argtypes = [ct.POINTER(ct.c_int), ct.c_char_p, ct.c_int,
                        ct.POINTER(ct.c_int32), ct.c_int]
    state = (ct.c_int*4)()
    positions = (ct.c_int32*(BUFFER+1))()
    rows, whole = [], hashlib.sha256()
    active = None
    cursor = 0
    with path.open('rb') as stream:
        if stamp(os.fstat(stream.fileno())) != identity:
            raise ValueError('Contact file changed before indexing')
        while data := stream.read(BUFFER):
            whole.update(data)
            count = scanner(state, data, len(data), positions, len(positions))
            if count < 0:
                raise ValueError('Invalid legacy endpoint array')
            view = memoryview(data)
            start = 0
            for i in range(count):
                marker = positions[i]
                if marker < 0:
                    start = -marker-1
                    row_start = cursor+start
                    active = hashlib.sha256()
                else:
                    active.update(view[start:marker])
                    rows.append([row_start, cursor+marker, active.hexdigest()])
                    active = None
            if active is not None:
                active.update(view[start:])
            cursor += len(data)
        if state[0] != 5 or stamp(os.fstat(stream.fileno())) != identity:
            raise ValueError('Incomplete or changed contact archive')
    return dict(format='dex.legacy-contact-index.v1', source=str(path), identity=identity,
                archive_sha256=whole.hexdigest(), rows=rows, indexed_bytes=cursor)


def _publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp=Path(stream.name)
        try:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp,path)
            directory=os.open(path.parent,os.O_RDONLY)
            try: os.fsync(directory)
            finally: os.close(directory)
        finally:
            tmp.unlink(missing_ok=True)


class LegacyRows(Sequence):
    def __init__(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        self.path = path
        identity = stamp(path.stat())
        key = hashlib.sha256(json.dumps([str(path),identity],separators=(',',':')).encode()).hexdigest()
        cache = Path(os.environ.get('DEX_CONTACT_INDEX_DIR',DEFAULT_CACHE)).resolve()
        if not cache.is_relative_to(ROOT):
            raise ValueError('Legacy index must reside in the approved PFS workspace')
        dest = cache/key[:2]/key
        dest.mkdir(parents=True,exist_ok=True)
        self.metadata_path = dest/'INDEX.sha256'
        started=time.monotonic()
        self.io = dict(index_built=False,archive_verification_bytes=0,range_bytes=0)
        with (dest/'index.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not self.metadata_path.exists():
                result=_build(path,identity)
                if expected and result['archive_sha256'] != expected:
                    raise ValueError('Legacy archive differs from its execution receipt')
                payload=json.dumps(result,separators=(',',':')).encode()
                sig=hashlib.sha256(payload).hexdigest()
                _publish(dest/(sig+'.json'),payload)
                _publish(self.metadata_path,sig.encode())
                self.io.update(index_built=True,archive_verification_bytes=identity[2])
            sig=self.metadata_path.read_text()
            if len(sig)!=64 or any(c not in '0123456789abcdef' for c in sig):
                raise ValueError('Invalid legacy index pointer')
            payload=(dest/(sig+'.json')).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=sig:
                raise ValueError('Damaged legacy contact index')
            result=json.loads(payload)
        if (result['identity']!=identity or result['source']!=str(path) or
                (expected and result['archive_sha256']!=expected) or stamp(path.stat())!=identity):
            raise ValueError('Changed legacy archive or incorrect execution digest')
        self.identity=identity
        self.sha256=result['archive_sha256']
        self.index=result['rows']
        self.io.update(index_bytes=len(payload),index_open_s=time.monotonic()-started)
    def __len__(self): return len(self.index)
    def __getitem__(self, key):
        if isinstance(key,slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        start,end,signature=self.index[key]
        with self.path.open('rb') as stream:
            if stamp(os.fstat(stream.fileno()))!=self.identity:
                raise ValueError('Changed legacy input')
            stream.seek(start); data=stream.read(end-start)
        self.io['range_bytes']+=len(data)
        if hashlib.sha256(data).hexdigest()!=signature:
            raise ValueError('Corrupt legacy contact range')
        return json.loads(data)
    def metadata(self): return dict(endpoints=len(self),archive_sha256=self.sha256)
    def rows(self,first_step=0,last_step=None):
        for i in range(first_step,len(self) if last_step is None else last_step+1): yield self[i]
    def materialize(self): return list(self)
    def __enter__(self): return self
    def __exit__(self,*exc): pass
