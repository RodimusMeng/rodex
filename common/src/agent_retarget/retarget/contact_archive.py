"""Write complete endpoint evidence atomically and read only requested rows."""
from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

_CHUNK = 8 * 1024 * 1024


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
