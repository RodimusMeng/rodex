"""Cold tool snapshot re-use inside one active, immutable program log. No cross-case pool."""
from contextvars import ContextVar
from hashlib import sha256
import errno
import json
import os
import stat
from agent_retarget.rgbd.visual_evidence import write

_last = ContextVar("prior_committed_tool_snapshot", default=None)

def _index(output):
    parent=output.parent
    if output.name!='program' or parent.parent.name!='session':
        return None
    digits=parent.name.removeprefix('round_')
    if not digits.isascii() or not digits.isdecimal() or len(digits)>12:
        return None
    i=int(digits)
    return i if parent.name==f'round_{i:03d}' else None

def committed(output, digest):
    """Called only after the original integrity check and durable RESULT.json."""
    i=_index(output)
    _last.set(None if i is None else (output,i,digest))

def snapshot(output, specs):
    """Reuse only the immediately preceding committed table, with an unchanged digest."""
    target=output/'TOOLS.json'
    prior=_last.get()
    if prior and prior[0].parent.parent==output.parent.parent and _index(output)==prior[1]+1:
        source=prior[0]/'TOOLS.json'
        expected=sha256(json.dumps(specs,indent=2).encode()).hexdigest()
        if expected==prior[2]:
            try:
                st=source.lstat()
                if (stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode)==0o600
                        and st.st_uid==os.geteuid() and st.st_gid==os.getegid()
                        and st.st_nlink<24000 and source.resolve(strict=True)==source):
                    os.link(source,target,follow_symlinks=False)
                    try:
                        now=target.lstat()
                        if (now.st_dev,now.st_ino,now.st_mode,now.st_uid,now.st_gid)==(
                                st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_gid):
                            fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
                            try:os.fsync(fd)
                            finally:os.close(fd)
                            return expected
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
                    target.unlink()
            except OSError as exc:
                if exc.errno not in (errno.EXDEV,errno.EOPNOTSUPP,errno.ENOENT,errno.EMLINK,
                                     errno.EACCES,errno.EPERM,errno.ENOSYS):
                    raise
    write(target,specs)
    return None

