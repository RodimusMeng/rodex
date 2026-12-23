"""Materialize detached files from a verified, read-only duplicate inventory.

Read only the requested members. A copy never replaces a production name or
shares its inode. Use the digest kept with the original deduplication receipt.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import stat


def materialize(inventory, digest, destination, members):
    raw = Path(inventory).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Inventory digest mismatch")
    record = json.loads(raw)
    base = Path(record["scope"]).resolve(strict=True)
    requested = set(members)
    if not requested:
        raise ValueError("Name at least one exact member")
    found = {}
    for expected, group in record["groups"]:
        for name, original in group:
            if name not in requested:
                continue
            part = Path(name)
            if (part.is_absolute() or not part.parts or ".." in part.parts
                    or str(part) != name or name in found or not stat.S_ISREG(original[1])):
                raise ValueError("Invalid archive member")
            found[name] = expected, original
    if requested != found.keys():
        raise ValueError("Requested member absent from inventory")
    destination = Path(destination)
    root = destination.parent.resolve(strict=True) / destination.name
    if (not destination.name or destination.name == ".." or root.is_relative_to(base)
            or root.is_symlink() or root.exists()):
        raise ValueError("Choose a new directory outside the archive")
    # Reserve this output exclusively. Remove only files we created on failure.
    root.mkdir(mode=0o700)
    try:
        for name, (expected, original) in found.items():
            src, dst = base / name, root / name
            if src.resolve(strict=True) != src:
                raise ValueError("Unexpected symlink in archive")
            dst.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            with src.open("rb") as source, dst.open("xb") as target:
                before = os.fstat(source.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size != original[2]:
                    raise ValueError("Unexpected stored file type or size")
                shutil.copyfileobj(source, target, 1 << 20)
                target.flush()
                os.fsync(target.fileno())
            with dst.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("Materialized file digest mismatch")
                uid, gid = original[5:7]
                st = os.fstat(f.fileno())
                if (st.st_uid, st.st_gid) != (uid, gid):
                    os.fchown(f.fileno(), uid, gid)
                os.fchmod(f.fileno(), original[1] & 0o777)
                os.utime(dst, ns=(st.st_atime_ns, original[4]))
                os.fsync(f.fileno())
            result = dst.stat()
            if (result.st_mtime_ns != original[4] or result.st_nlink != 1
                    or result.st_size != original[2] or stat.S_IMODE(result.st_mode) != stat.S_IMODE(original[1])):
                raise ValueError("Detached copy metadata mismatch")
    except BaseException:
        shutil.rmtree(root)
        raise
    return len(found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("destination", type=Path)
    parser.add_argument("members", nargs="+")
    print(materialize(**vars(parser.parse_args())))
