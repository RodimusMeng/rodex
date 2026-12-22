"""Share only a previous, published, read-only prepared trajectory inside the same Prelude revision family."""
from contextlib import contextmanager
from contextvars import ContextVar
import os, re, stat, shutil, tempfile
from pathlib import Path

_parent = ContextVar("published_prepared_parent", default=None)

@contextmanager
def prepared_parent(record):
    token = _parent.set((record, None))
    try:
        yield
    finally:
        _parent.reset(token)

def reuse_canonical(source, target, current):
    record, _ = _parent.get() or (None, None)
    if not isinstance(record, dict) or record.get("original_reference_read_only") is not True:
        return False
    if source.name != "CANONICAL_SOURCE.npz" or target.name != source.name:
        return False
    if not isinstance(current, dict) or not isinstance(current.get("input_sha256"), dict):
        return False
    expected = current["input_sha256"].get(str(source))
    if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
        return False
    name, seals = record.get("prepared"), record.get("input_sha256")
    if not isinstance(name, str) or not isinstance(seals, dict):
        return False
    old = Path(name)/source.name
    if seals.get(str(old)) != expected or old == target:
        return False
    # This narrow path excludes author scenes, workbench edits and hand trajectories.
    for f in (old, target):
        if not f.is_absolute() or f.parts[-3:-1] != ("provided_reference", "prepared"):
            return False
        if len(f.parts)<6 or not re.fullmatch("native_revision_[a-f0-9]{20}", f.parts[-4]):
            return False
    if old.parents[3] != target.parents[3] or old.parents[3].name != "scene_completion":
        return False
    if source != target.parents[2]/"scene"/source.name:
        return False
    try:
        if old.resolve(strict=True) != old or target.parent.resolve(strict=True) != target.parent:
            return False
        previous, new = old.lstat(), source.lstat()
        if (previous.st_mode != (stat.S_IFREG | 0o600) or new.st_mode != previous.st_mode or
                (previous.st_uid, previous.st_gid, previous.st_size) != (new.st_uid, new.st_gid, new.st_size)
                or previous.st_dev != new.st_dev or previous.st_nlink >= 24000 or new.st_nlink != 1 or os.listxattr(old) or os.listxattr(source)):
            return False
        prior_scene = record.get("scene")
        if not isinstance(prior_scene, str) or old.samefile(Path(prior_scene)/source.name):
            return False
        os.link(old, target, follow_symlinks=False)
    except FileExistsError:
        raise
    except (OSError, RuntimeError):
        return False

    # The publisher already hashes both sides before handing the scene to any reader.
    _parent.set((record, (source, target, expected, previous.st_dev, previous.st_ino)))
    return True


def before_publication(record, digest):
    """Use already measured input digests. Never copy from a modified candidate."""
    _, pending = _parent.get() or (None, None)
    if pending is None:
        return
    source, target, expected, device, inode = pending
    hashes = record["input_sha256"]
    if (record.get("original_reference_read_only") is not True
            or Path(record["prepared"]) != target.parent
            or Path(record["scene"]) != source.parent
            or hashes.get(str(source)) != expected or str(target) not in hashes):
        raise ValueError("Prepared trajectory source or scope changed")
    meta = target.lstat()
    if (meta.st_dev, meta.st_ino) != (device, inode):
        raise ValueError("Prepared trajectory changed during publication")
    if hashes[str(target)] == expected:
        return
    # Damaged prior archive: detach only the new unpublished path. Its original
    # scene is the authoritative copy and is still checked by the normal reader.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copy2(source, tmp)
        verified = digest(tmp)
        if verified != expected:
            raise ValueError("Unstable source trajectory")
        os.replace(tmp, target)
        hashes[str(target)] = verified
    finally:
        tmp.unlink(missing_ok=True)
