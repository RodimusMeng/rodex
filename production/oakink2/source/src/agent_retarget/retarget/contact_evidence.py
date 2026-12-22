"""Read signed replay endpoints without changing the original receipt or archive."""
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
import re

from .contact_archive import read_inspection_contacts, _inspection_digest, _stamp


_SHARD_NAME = re.compile(r'CONTACTS\.([a-f0-9]{64})\.arrow')


class ReplayContacts(Sequence):
    """Reopenable contact sequence for stages and tools spanning several requests.

    An indexed window holds a reader only for that request. Its input bindings
    include the signed manifest and the exact content-addressed child paths.
    Full publication checks the bytes of every binding separately.
    """

    def __init__(self, path, expected_sha256=None):
        self.declared_path = Path(path).absolute()
        self.path = self.declared_path.resolve()
        marker = self._marker(self.path)
        self.indexed = self.path.name.endswith('CONTACTS.json') and marker == b'{'
        self._managed = self.indexed or (self.path.name == 'CONTACTS.json' and marker == b'[')
        self._legacy = None
        self._shards = {}
        self._source_clock = None
        if self.indexed:
            if not expected_sha256:
                raise ValueError('An indexed contact archive requires the matching EXECUTION.json signature')
            self.sha256 = expected_sha256
            with self.open() as reader:
                self._length = len(reader)
                metadata = reader.metadata()
            if metadata.get('format') != 'dex.contact-arrow.v1':
                raise ValueError('Unsupported native contact archive format')
            self._source_clock = tuple(metadata['clocks']['source_s'])
            for entry in metadata['shards']:
                match = _SHARD_NAME.fullmatch(entry['name'])
                if match is None or match[1] != entry['sha256']:
                    raise ValueError('Invalid signed native contact shard name')
                child = self.path.parent / entry['name']
                if child.is_symlink() or not child.is_file() or child in self._shards:
                    raise ValueError('A signed native contact shard is missing, repeated or not a regular archive member')
                stats = child.stat()
                if stats.st_size != entry['bytes']:
                    raise ValueError('A signed native contact shard has the wrong size')
                self._shards[child] = (entry['sha256'], _stamp(stats))
        elif self._managed:
            self.sha256 = expected_sha256
            with self.open() as reader:
                self._length, self.sha256 = len(reader), reader.sha256
        else:
            self._legacy, self.sha256 = read_inspection_contacts(self.path, expected_sha256)
            self._length = len(self._legacy)

    @staticmethod
    def _marker(path):
        with path.open('rb') as stream:
            return stream.read(4096).lstrip()[:1]

    @classmethod
    def is_indexed(cls, path):
        path = Path(path)
        return path.name.endswith('CONTACTS.json') and cls._marker(path) == b'{'

    def validate_clock(self, source_clock):
        if len(source_clock) != self._length or (self._source_clock is not None and
                tuple(map(float, source_clock)) != self._source_clock):
            raise ValueError('Contact evidence and actual execution source clock differ')

    @property
    def bindings(self):
        return {str(self.declared_path): self.sha256,
                **{str(self.declared_path.parent / path.name): sha for path, (sha, _) in self._shards.items()}}

    def verify(self):
        """Reject edits between calls, rehashing a child only if its identity changed."""
        if not self._managed:
            read_inspection_contacts(self.path, self.sha256)
            return
        with self.open():
            for path, (signature, identity) in self._shards.items():
                if path.is_symlink():
                    raise ValueError('A signed native contact shard path was replaced')
                current = _stamp(path.stat())
                if current != identity:
                    if _inspection_digest(path, current) != signature:
                        raise ValueError('A signed native contact shard changed')
                    self._shards[path] = signature, current

    @contextmanager
    def open(self):
        if not self._managed:
            yield self._legacy
            return
        from .contact_ipc import indexed_session
        with indexed_session(self.path, expected_sha256=self.sha256) as reader:
            yield reader

    def __len__(self):
        return self._length

    def __iter__(self):
        with self.open() as reader:
            yield from reader

    def __getitem__(self, index):
        with self.open() as reader:
            return reader[index]

    def summaries(self):
        with self.open() as reader:
            yield from (reader.summaries() if self.indexed else reader)

    def rows(self, first_step, last_step):
        """Yield an inclusive window of actual recorded control endpoints."""
        if not 0 <= first_step <= last_step < len(self):
            raise IndexError('Contact endpoint window is outside the recorded archive')
        with self.open() as reader:
            if self._managed:
                yield from reader.rows(first_step=first_step, last_step=last_step)
            else:
                for index in range(first_step, last_step + 1):
                    yield reader[index]


def contact_channel(execution, receipt):
    """Honor the native endpoint channel first when it was explicitly signed."""
    folder = Path(execution)
    recorded = receipt.get('input_sha256', {})
    native = folder / 'CONTACTS.json'
    if 'CONTACTS.json' in recorded and (not native.is_file() or ReplayContacts.is_indexed(native)):
        return ReplayContacts(native, recorded['CONTACTS.json'])
    for name in ('contact_observations.json', 'CONTACTS.json'):
        path = folder / name
        if path.is_file():
            return ReplayContacts(path, recorded.get(name))
    return None
