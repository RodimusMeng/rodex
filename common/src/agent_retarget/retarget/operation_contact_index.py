"""Index byte ranges of the ordinary operation contact report on the source phase clock."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from agent_retarget.common import atomic_text

LISTS = {'pairs', 'object_motion', 'concurrent_loads', 'hand_material_runs'}
MAPS = {'phases', 'drive_checks'}
FORMAT = 'operation-phase-byte-ranges-v1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def signed_json(path, expected):
    raw = Path(path).read_bytes()
    if sha(raw) != expected:
        raise ValueError('Contact index contents changed')
    return json.loads(raw), len(raw)


def encode(report, stream=None):
    """Match the archived json.dumps(indent=2) bytes while indexing each phase entry."""
    at = 0
    checksum = hashlib.sha256()
    phases = {}
    shared = {}
    empty_lists = [k for k in report if k in LISTS]
    empty_maps = [k for k in report if k in MAPS]
    def emit(data):
        nonlocal at
        checksum.update(data)
        if stream is not None:
            stream.write(data)
        at += len(data)
    def value_at(value, indent):
        raw = json.dumps(value, indent=2, allow_nan=False).replace('\n','\n'+' '*indent).encode()
        ref = [at, len(raw), sha(raw)]
        emit(raw)
        return ref
    emit(b'{')
    for i, (field, entries) in enumerate(report.items()):
        emit((b',\n' if i else b'\n') + b'  '+json.dumps(field).encode()+b': ')
        if field not in LISTS and field not in MAPS:
            shared[field] = value_at(entries, 2)
            continue
        is_map = field in MAPS
        emit(b'{' if is_map else b'[')
        iterator = entries.items() if is_map else ((row['phase_id'], row) for row in entries)
        for j,(phase,row) in enumerate(iterator):
            emit((b',\n' if j else b'\n')+b'    ')
            if is_map:
                emit(json.dumps(phase).encode()+b': ')
            refs = phases.setdefault(phase, {})
            ref = value_at(row,4)
            if is_map:
                refs[field] = ref
            else:
                refs.setdefault(field,[]).append(ref)
        if entries:
            emit(b'\n  ')
        emit(b'}' if is_map else b']')
    emit(b'\n}' if report else b'}')
    from .operation_contacts import hand_penetration_witnesses
    return dict(format=FORMAT, hand_penetration_witnesses=hand_penetration_witnesses(report),
                source_sha256=checksum.hexdigest(), source_bytes=at,
                list_fields=empty_lists, map_fields=empty_maps, shared=shared, phases=phases)


def publish_index(folder, index):
    encoded=json.dumps(index, separators=(',',':'))
    signature=sha(encoded.encode())
    path=folder/f'operation-index-{signature}.json'
    atomic_text(path,encoded)
    return dict(path=str(path.resolve()),sha256=signature)


def write_report(path, report):
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.operation-',delete=False) as f:
        tmp=Path(f.name)
        try:
            index=encode(report,f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    index['file_stamp']=stamp(path.stat())
    return index['source_sha256'],publish_index(path.parent,index)


def legacy_index(seal, cache):
    path=Path(seal['path'])
    cache=Path(cache)/seal['sha256']
    cache.mkdir(parents=True,exist_ok=True)
    marker=cache/'derived.json'
    with (cache/'index.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=stamp(path.stat())
        if marker.is_file():
            saved=json.loads(marker.read_bytes())
            if saved['file_stamp']==current:
                return saved['reference']
        raw=path.read_bytes()
        if sha(raw)!=seal['sha256'] or current!=stamp(path.stat()):
            raise ValueError('Retained operation contact report changed')
        index=encode(json.loads(raw))
        if index['source_sha256']!=seal['sha256']:
            # Older pretty printers may differ. Preserve their exact semantics on the compatibility path.
            return None
        index['file_stamp']=current
        ref=publish_index(cache,index)
        atomic_text(marker,json.dumps(dict(file_stamp=current,reference=ref)))
        return ref


def read_phase(seal, phase, *, index_ref=None, cache=None):
    path=Path(seal['path'])
    if index_ref is None and cache is not None:
        index_ref=legacy_index(seal,cache)
    if index_ref is None:
        raw=path.read_bytes()
        if sha(raw)!=seal['sha256']:
            raise ValueError('Retained contact measurements changed')
        return json.loads(raw),dict(mode='verified_legacy_full_read',payload_bytes=len(raw))
    index,n=signed_json(index_ref['path'],index_ref['sha256'])
    if index['format']!=FORMAT or index['source_sha256']!=seal['sha256']:
        raise ValueError('Operation contact index belongs to another report')
    refs=index['phases'].get(phase,{})
    io=dict(mode='signed_phase_ranges',index_bytes=n,payload_bytes=0,integrity_recheck_bytes=0)
    with path.open('rb') as f:
        st=stamp(os.fstat(f.fileno()))
        if st!=index['file_stamp']:
            if hashlib.file_digest(f,'sha256').hexdigest()!=seal['sha256']:
                raise ValueError('Retained operation contact report changed')
            io['integrity_recheck_bytes']=st[2]
        def read(ref):
            offset,size,signature=ref
            if offset<0 or size<0 or offset+size>st[2]:
                raise ValueError('Invalid operation byte range')
            f.seek(offset); payload=f.read(size)
            if sha(payload)!=signature:
                raise ValueError('Changed operation contact range')
            io['payload_bytes']+=len(payload)
            return json.loads(payload)
        value={field:read(ref) for field,ref in index['shared'].items()}
        value.update({field:[read(ref) for ref in refs.get(field,())] for field in index['list_fields']})
        value.update({field:{phase:read(refs[field])} if field in refs else {} for field in index['map_fields']})
        if stamp(os.fstat(f.fileno()))!=st or stamp(path.stat())!=st:
            raise ValueError('Operation contact archive replaced during node read')
    return value,io
