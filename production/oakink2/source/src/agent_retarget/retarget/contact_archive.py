"""Write complete endpoint evidence atomically and read only requested rows."""
from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

# The native writer uses indent=2 with an array of objects. Only a complete
# top-level row closes at indentation level one, including a standalone {}.
_ROW_END = re.compile(rb'\n  (?:}|\{\})(?P<comma>,?)(?=\n)')
_CHUNK = 8 * 1024 * 1024
_CONTACT_BLOCK = 8 * 1024 * 1024


class ContactWriter:
    """Preserve the original json.dumps(rows, indent=2) file bytes."""

    def __init__(self, path):
        self.path = Path(path)
        self.count = 0

    def __enter__(self):
        self.count = 0
        self._digest = hashlib.sha256()
        self._sealed_identity = None
        self.stream = tempfile.NamedTemporaryFile(mode='wb', dir=self.path.parent,
                                                  prefix='.'+self.path.name+'.', delete=False)
        return self

    def write(self, payload):
        """Hash the exact bytes accepted by the final archive stream."""
        written = self.stream.write(payload)
        if written != len(payload):
            raise OSError('Short write to native contact archive')
        self._digest.update(payload)
        return written

    def sealed_sha256(self):
        if self._sealed_identity is None or _stamp(self.path.stat()) != self._sealed_identity:
            raise ValueError('Contact archive is unsealed or changed since publication')
        return self._digest.hexdigest()

    @staticmethod
    def _indented(value, spaces):
        margin = b' ' * spaces
        return json.dumps(value, indent=2).encode('utf-8').replace(b'\n', b'\n'+margin)

    def _start_row(self):
        self.write(b',\n' if self.count else b'[\n')
        self.count += 1

    def append(self, row):
        self._start_row()
        self.write(b'  ' + self._indented(row,2))

    def append_generated(self, object_ids, measure):
        """Receive solver patches immediately; retain only bounded serialized blocks."""
        if not object_ids:
            self.append({})
            return
        self._start_row()
        self.write(b'  {\n')
        for position, object_id in enumerate(object_ids):
            if position:
                self.write(b',\n')
            self.write(b'    '+self._indented(object_id,4)+b': {\n')
            # The established schema places per-object sums ahead of the
            # detailed list. Only this object's serialized pieces are buffered.
            with tempfile.SpooledTemporaryFile(max_size=_CONTACT_BLOCK,
                                              mode='w+b', dir=self.path.parent) as block:
                count=0

                def emit(patch):
                    nonlocal count
                    if count:
                        block.write(b',\n')
                    block.write(b'        '+self._indented(patch,8))
                    count+=1

                fields=measure(object_id,emit)
                if fields.get('contacts','missing') is not None:
                    raise ValueError('Generated contacts require a streamed contacts field')
                for index,(name,value) in enumerate(fields.items()):
                    if index:
                        self.write(b',\n')
                    self.write(b'      '+self._indented(name,6)+b': ')
                    if name=='contacts':
                        self.write(b'[')
                        if count:
                            self.write(b'\n')
                            block.seek(0)
                            shutil.copyfileobj(block,self,length=_CONTACT_BLOCK)
                            self.write(b'\n      ')
                        self.write(b']')
                    else:
                        self.write(self._indented(value,6))
            self.write(b'\n    }')
        self.write(b'\n  }')

    def __exit__(self, exc_type, exc, traceback):
        temp = Path(self.stream.name)
        try:
            with self.stream:
                if exc_type is None:
                    self.write(b'\n]' if self.count else b'[]')
                    self.stream.flush()
                    os.fsync(self.stream.fileno())
                    os.replace(temp, self.path)
                    directory = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
                    self._sealed_identity = _stamp(os.fstat(self.stream.fileno()))
        finally:
            temp.unlink(missing_ok=True)


def _stamp(stat):
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def _ends(stream):
    offset,carry=1,b''
    stream.seek(offset)
    while True:
        chunk=stream.read(_CHUNK)
        data=carry+chunk
        # Keep longer than the maximum marker so matching at buffer boundaries
        # cannot lose an adjacent empty record or its final comma.
        cutoff=max(0,len(data)-16) if chunk else len(data)
        for match in _ROW_END.finditer(data):
            if match.start()>=cutoff:
                break
            yield offset+match.start('comma'), offset+match.end()+1, bool(match.group('comma'))
        if not chunk:
            return
        offset+=cutoff
        carry=data[cutoff:]


@lru_cache(maxsize=8)
def _offsets(path,identity):
    with path.open('rb') as stream:
        if _stamp(os.fstat(stream.fileno()))!=identity:
            raise ValueError('Contact archive changed while opening its row index')
        prefix=stream.read(2)
        if prefix==b'[]' and not stream.read(1):
            return ()
        if prefix!=b'[\n':
            return None
        total=identity[2]
        stream.seek(-2,os.SEEK_END)
        if stream.read()!=b'\n]':
            return None
        rows=[]
        cursor=2
        saw_final=False
        for end,next_start,comma in _ends(stream):
            row_start=cursor+2
            if saw_final or row_start>=end:
                return None
            rows.append((row_start,end))
            cursor=next_start
            saw_final=not comma
        if _stamp(os.fstat(stream.fileno()))!=identity:
            raise ValueError('Contact archive changed during indexing')
        return tuple(rows) if saw_final and cursor==total-1 else None


class ContactRows(Sequence):
    def __init__(self, path, offsets, identity):
        self.path,self.offsets,self.identity=path,offsets,identity

    def __len__(self):
        return len(self.offsets)

    def _read(self, stream, index):
        start,end=self.offsets[index]
        stream.seek(start)
        value=json.loads(stream.read(end-start))
        if not isinstance(value,dict):
            raise ValueError('Native endpoint contact record must be a JSON object')
        return value

    def _check(self, stream):
        if _stamp(os.fstat(stream.fileno()))!=self.identity:
            raise ValueError('Contact archive changed after its row index was built')

    def __getitem__(self,index):
        if isinstance(index,slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with self.path.open('rb') as stream:
            self._check(stream)
            return self._read(stream,index)

    def __iter__(self):
        with self.path.open('rb') as stream:
            self._check(stream)
            for index in range(len(self)):
                yield self._read(stream,index)


class MappedContactRows(Sequence):
    """Apply normalizations one archived frame at a time."""

    def __init__(self, source, transform):
        self.source,self.transform=source,transform

    def __iter__(self):
        return map(self.transform,self.source)

    def __len__(self):
        return len(self.source)

    def __getitem__(self,index):
        if isinstance(index,slice):
            return [self.transform(value) for value in self.source[index]]
        return self.transform(self.source[index])


@lru_cache(maxsize=8)
def _inspection_digest(path, identity):
    with path.open('rb') as stream:
        if _stamp(os.fstat(stream.fileno())) != identity:
            raise ValueError('Contact archive changed before verification')
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(_CHUNK), b''):
            sha.update(block)
        if _stamp(os.fstat(stream.fileno())) != identity:
            raise ValueError('Contact archive changed during verification')
    return sha.hexdigest()


def read_inspection_contacts(path, expected_sha256):
    from .contact_ipc import indexed_session
    rows=indexed_session(path,expected_sha256)
    return rows,rows.sha256


def read_contact_archive(path):
    from .contact_ipc import indexed_session
    return indexed_session(path)
