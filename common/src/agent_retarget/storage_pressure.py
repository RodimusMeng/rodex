"""Pause new model requests on storage pressure. Never retry a model, program or tool."""
import errno
import fcntl
import os
import stat
import time
from pathlib import Path

RESERVE_BYTES = 4 << 30
HEADER = b'rodex:durable-commit-reserve:v1\n'
ENV = 'DEX_RUA_COMMIT_RESERVE'
NAME = '.rodex-commit-reserve.bin'
CAPACITY_ERRORS = (errno.ENOSPC, errno.EDQUOT)


def _valid(st):
    return (stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.geteuid()
            and stat.S_IMODE(st.st_mode) == 0o600)


def armed(path):
    st = os.stat(path, follow_symlinks=False)
    return _valid(st) and st.st_size == RESERVE_BYTES and st.st_blocks * 512 >= RESERVE_BYTES


def release(path):
    """The only disposable allocation is our checked, dedicated reserve on this volume."""
    path = Path(path)
    if path.name != NAME or path.resolve(strict=True) != path:
        raise ValueError('Wrong storage reserve')
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        st = os.fstat(fd)
        if not os.path.samestat(st, path.lstat()):
            return False
        if not _valid(st) or os.pread(fd, len(HEADER), 0) != HEADER:
            raise ValueError('Untrusted storage reserve')
        if st.st_size == len(HEADER):
            return False
        if st.st_size != RESERVE_BYTES:
            raise ValueError('Unexpected storage reserve size')
        os.ftruncate(fd, len(HEADER))
        os.fsync(fd)
        return True
    finally:
        os.close(fd)


def wait_for_storage():
    """Before new work only. Previously received replies and tool results commit first."""
    reserve = os.environ.get(ENV)
    if reserve:
        while not armed(reserve):
            time.sleep(4.0 + (os.getpid() % 101) / 50.0)


def durable_write(operation, path, *args, **kwargs):
    """Only for idempotent local persistence of an already computed value."""
    reserve = os.environ.get(ENV)
    if not reserve:
        return operation(path, *args, **kwargs)
    delay = 0.1
    while True:
        try:
            return operation(path, *args, **kwargs)
        except OSError as exc:
            if exc.errno not in CAPACITY_ERRORS:
                raise
            parent = Path(path).parent
            while not parent.exists() and parent.parent != parent:
                parent = parent.parent
            if parent.stat().st_dev != os.stat(reserve, follow_symlinks=False).st_dev:
                raise
            release(reserve)
            time.sleep(delay)
            delay = min(8.0, delay * 2)


def atomic_npz(encode, path, /, *arrays, **named):
    """Publish a prepared array set. Only serialization may repeat on quota exhaustion.

    Identical NumPy encoder, options, order and compression. Stream targets are
    owned by their caller. This does not run a solver, sandbox or model.
    """
    if hasattr(path, 'write'):
        return encode(path, *arrays, **named)
    target = Path(path)
    if not str(target).endswith('.npz'):
        target = Path(str(target) + '.npz')
    return durable_write(_publish_npz, target, encode, arrays, named)


def _publish_npz(target, encode, arrays, named):
    import tempfile
    # The final name stays bound to the previous complete archive until rename.
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix='.' + target.name + '.', suffix='.partial')
    try:
        with os.fdopen(fd, 'wb') as stream:
            value = encode(stream, *arrays, **named)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
        temp = None
        folder = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
        return value
    finally:
        if temp is not None:
            Path(temp).unlink(missing_ok=True)
